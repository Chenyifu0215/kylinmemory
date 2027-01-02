from __future__ import annotations

from unittest.mock import patch

import pytest

from kylinmemory.atom.extraction import (
    AtomCandidate,
    OpenAICompatibleAtomExtractor,
    SemanticExtractionResponseError,
    _deduplicate_and_select_candidates,
    _l1_extraction_tool,
    _parse_scene_extraction,
    _user_anchored_messages,
)


def test_extractor_accepts_normative_atom_fields():
    atom, = _parse_scene_extraction([{
        "scene_name": "runtime", "message_ids": [7],
        "memories": [dict(content="项目使用 Python。", type="fact", priority=90, source_message_ids=[7])],
    }])
    assert atom.type == "fact"
    assert atom.priority == 90
    assert atom.source_message_ids == [7]
    assert atom.metadata == {}


def test_extraction_requests_entities_even_if_empty():
    schema = _l1_extraction_tool()["function"]["parameters"]
    scene = schema["properties"]["scenes"]["items"]
    memory = scene["properties"]["memories"]["items"]
    assert "entities" in memory["required"]
    assert memory["properties"]["entities"].get("minItems", 0) == 0


def test_missing_priority_fallback_only_for_directly_sourced_explicit_facts():
    raw = {"type": "fact", "source_message_ids": [7]}
    parsed = _parse_scene_extraction([{
        "scene_name": "环境", "message_ids": [7],
        "memories": [
            dict(raw, content="项目使用 Python。", entities=[]),
            dict(raw, content="低分", priority=50),
            dict(raw, content="无效分", priority="bad"),
            dict(raw, content="无来源", source_message_ids=[]),
            dict(raw, content="错误来源", source_message_ids=["bad"]),
            dict(raw, content="绝对指令", type="instruction"),
            dict(content="缺少分类", source_message_ids=[7]),
        ],
    }])
    atom, = _deduplicate_and_select_candidates(parsed, limit=10)
    assert (atom.content, atom.priority, atom.entities) == ("项目使用 Python。", 60, [])


@pytest.mark.parametrize("invalid", ['{"memories":[]}', "Result: []", {"memories": []}, None])
def test_scene_parser_requires_decoded_scene_list(invalid):
    with pytest.raises(SemanticExtractionResponseError) as error:
        _parse_scene_extraction(invalid)
    assert error.value.diagnostic_code == "tool_arguments_invalid"


def test_scene_parser_keeps_valid_items_and_scene_evidence():
    memories = _parse_scene_extraction([{
        "scene_name": "运行时", "message_ids": ["7", "bad-id"],
        "memories": [
            None, {"content": "日期无效", "event_start": "2025-02-29"},
            {"content": "项目使用 Python。", "type": "fact", "priority": 90},
        ],
    }])
    atom, = memories
    assert atom.scene_name == "运行时"
    assert atom.source_message_ids == [7]
    assert atom.event_start is None and atom.event_end is None


def test_scene_parser_preserves_explicit_ids_over_scene_ids():
    atom, = _parse_scene_extraction([{
        "scene_name": "个人习惯", "message_ids": [7, 8],
        "memories": [{"content": "用户喜欢骑行。", "type": "persona", "priority": 70,
                      "source_message_ids": ["7"]}],
    }])
    assert atom.source_message_ids == [7]


def test_user_anchored_messages_keep_only_nearest_assistant_question():
    messages = [
        {"message_id": 1, "role": "user", "content": "help"},
        {"message_id": 2, "role": "assistant", "content": "progress one"},
        {"message_id": 3, "role": "assistant", "content": "Do you live in Changsha?"},
        {"message_id": 4, "role": "tool", "content": "internal output"},
        {"message_id": 5, "role": "user", "content": "Yes."},
    ]

    assert [
        message["message_id"]
        for message in _user_anchored_messages(messages)
    ] == [1, 3, 5]


def test_extractor_accepts_valid_empty_result_without_retry():
    from tests.helpers import response

    extractor = OpenAICompatibleAtomExtractor(max_attempts=2, retry_base_delay_seconds=0)
    empty = response("l1_memory_extraction", {"scenes": []})
    with patch("kylinmemory.llm.client.call_llm", return_value=empty) as request:
        batch = extractor.extract([{"id": 1, "role": "user", "content": "Nice weather today."}])

    request.assert_called_once()
    assert batch.memories == []


def test_extractor_retries_invalid_response_and_requires_user_evidence(monkeypatch):
    extractor = OpenAICompatibleAtomExtractor(
        max_attempts=2,
        retry_base_delay_seconds=0,
        max_memories=10,
    )
    calls = []

    def request(messages, **_kwargs):
        calls.append([message["message_id"] for message in messages])
        if len(calls) == 1:
            raise SemanticExtractionResponseError("tool_arguments_invalid")
        return [
            AtomCandidate(
                content="The user lives in Changsha.",
                type="persona",
                priority=80,
                scene_name="Residence",
                source_message_ids=[10, 11],
                metadata={},
            ),
            AtomCandidate(
                content="The assistant guessed another residence.",
                type="persona",
                priority=80,
                scene_name="Residence",
                source_message_ids=[10],
                metadata={},
            ),
        ]

    monkeypatch.setattr(extractor, "_request", request)
    batch = extractor.extract(
        [
            {
                "id": 10,
                "role": "assistant",
                "content": "Do you live in Changsha?",
            },
            {"id": 11, "role": "user", "content": "Yes."},
        ]
    )

    assert calls == [[10, 11], [10, 11]]
    assert [memory.content for memory in batch.memories] == [
        "The user lives in Changsha."
    ]


def test_scene_extraction_deduplicates_only_same_occurrence():
    memories = _parse_scene_extraction([{
        "scene_name": "旅行", "message_ids": [7],
        "memories": [
            dict(content="去北京", priority=80, type="fact", event_start=month)
            for month in ["2025-03", "2025-03", "2025-06"]
        ],
    }])
    selected = _deduplicate_and_select_candidates(memories, limit=5)
    assert [item.event_start for item in selected] == ["2025-03", "2025-06"]


def test_same_statement_with_multiple_types_competes_once():
    base = dict(content="用户要求改动前确认方案", scene_name="项目协作",
                source_message_ids=[7], metadata={})
    candidates = [
        AtomCandidate(**base, type="method", priority=90),
        AtomCandidate(**base, type="instruction", priority=-1),
        AtomCandidate(**base, type="fact", priority=60, event_start="2026-12"),
    ]
    assert _deduplicate_and_select_candidates(candidates, limit=3) == candidates[1:]


def test_identical_chunk_results_preserve_both_proofs_and_entities():
    base = dict(type="fact", content="Caroline started counseling", scene_name="Career", metadata={})
    first = AtomCandidate(**base, priority=75, source_message_ids=[11], entities=["Caroline"], keywords=["therapy"])
    second = AtomCandidate(**base, priority=80, source_message_ids=[12], entities=["counseling"], keywords=["Caroline"])
    merged, = _deduplicate_and_select_candidates([first, second], limit=2)
    assert merged.priority == 80 and merged.source_message_ids == [11, 12]
    assert merged.entities == ["counseling", "Caroline"] and merged.keywords == ["therapy"]


def test_invalid_candidate_cannot_displace_valid_fact():
    base = dict(content="项目使用 SQLite", scene_name="项目开发",
                source_message_ids=[7])
    valid = AtomCandidate(**base, type="fact", priority=60)
    invalid = AtomCandidate(**base, type="fact", priority=90, metadata={"status": "done"})
    assert _deduplicate_and_select_candidates([invalid, valid], limit=1) == [valid]


def test_optional_keyword_filter_runs_before_candidate_limit():
    common = dict(type="fact", scene_name="项目", priority=80, content="星桥支持备份",
                  source_message_ids=[1], entities=["星桥", "Kylin Memory"])
    assert not AtomCandidate(**common).keywords
    terms = ["星桥", "ＫＹＬＩＮ   memory", "备份", "恢复", "归档", "星桥项目", "备份策略", "快照"]
    assert AtomCandidate(**common, keywords=terms).keywords == terms[2:]
