from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from kylinmemory.llm.adapters import build_anthropic_kwargs
from kylinmemory.atom.extraction import (
    L1_EXTRACTION_TOOL_NAME,
    OpenAICompatibleAtomExtractor,
    SemanticExtractionResponseError,
    _l1_extraction_tool,
)
from kylinmemory.llm.client import (
    call_llm,
    _build_call_kwargs,
    _CodexCompletionsAdapter,
    extract_tool_call_arguments,
)
from kylinmemory.scene.consolidation import (
    L2_SCENE_TOOL,
    L2_SCENE_TOOL_NAME,
    OpenAICompatibleSceneConsolidator,
)
from kylinmemory.atom.models import Atom
from kylinmemory.scene.storage import ScenarioStore
from kylinmemory.atom.prompts import (
    CONFLICT_DETECTION_SYSTEM_PROMPT,
    EXTRACT_MEMORIES_SYSTEM_PROMPT,
)
from kylinmemory.atom.conflict import _L1_CONFLICT_TOOL_NAME, _l1_conflict_tool
from kylinmemory.pipeline.manager import MemoryPipelineManager


def _response(tool_name: str, arguments):
    encoded = (
        json.dumps(arguments, ensure_ascii=False)
        if isinstance(arguments, dict)
        else arguments
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name=tool_name, arguments=encoded
            ))
        ]))]
    )


def _text_response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            content=content,
            tool_calls=None,
        ))]
    )


def _atom(record_id: str, content: str) -> Atom:
    return Atom.from_mapping({
        "id": record_id,
        "content": content,
        "type": "persona",
        "priority": 80,
        "scene_name": "学习偏好",
        "source_message_ids": [1],
        "metadata": {},
    }, new_id=False)


def test_l1_extractor_requests_and_consumes_required_tool_call(caplog):
    response = _response(L1_EXTRACTION_TOOL_NAME, {
        "scenes": [{
            "scene_name": "学习偏好",
            "message_ids": [1],
            "memories": [{
                "content": "用户喜欢数学。",
                "type": "persona",
                "priority": 80,
                "source_message_ids": [1],
                "metadata": {},
            }],
        }],
    })
    extractor = OpenAICompatibleAtomExtractor(max_attempts=1)
    with caplog.at_level("INFO", logger="kylinmemory.common.diagnostics"):
        with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
            result = extractor.extract(
                [{"id": 1, "role": "user", "content": "我喜欢数学"}],
                session_id="session-l1",
            )

    assert len(result.memories) == 1
    kwargs = call.call_args.kwargs
    assert kwargs["tools"][0]["function"]["name"] == L1_EXTRACTION_TOOL_NAME
    assert kwargs["tool_choice"]["type"] == "function"
    event = json.loads(
        next(
            record.getMessage().split(" ", 1)[1]
            for record in caplog.records
            if record.getMessage().startswith("MEMORY_LLM_INPUT ")
        )
    )
    assert event["layer"] == "L1"
    assert event["session_id"] == "session-l1"
    assert "我喜欢数学" in event["messages"][1]["content"]
    assert event["tools"][0]["function"]["name"] == L1_EXTRACTION_TOOL_NAME
    output = json.loads(
        next(
            record.getMessage().split(" ", 1)[1]
            for record in caplog.records
            if record.getMessage().startswith("MEMORY_LLM_OUTPUT ")
        )
    )
    assert output["layer"] == "L1"
    assert output["session_id"] == "session-l1"
    assert (
        output["response"]["choices"][0]["message"]["tool_calls"][0]
        ["function"]["name"]
        == L1_EXTRACTION_TOOL_NAME
    )


def test_l1_extractor_rejects_text_json_without_tool_call():
    response = _text_response('{"scenes": []}')
    extractor = OpenAICompatibleAtomExtractor(max_attempts=1)

    with patch("kylinmemory.llm.client.call_llm", return_value=response):
        with pytest.raises(SemanticExtractionResponseError) as exc_info:
            extractor.extract([{"id": 1, "role": "user", "content": "我喜欢数学"}])

    assert exc_info.value.diagnostic_code == "tool_call_missing_or_invalid"


def test_l1_extractor_rejects_tool_arguments_without_scenes_array():
    extractor = OpenAICompatibleAtomExtractor(max_attempts=1)

    with patch(
        "kylinmemory.llm.client.call_llm",
        return_value=_response(L1_EXTRACTION_TOOL_NAME, {"scenes": {}}),
    ):
        with pytest.raises(SemanticExtractionResponseError) as exc_info:
            extractor.extract([{"id": 1, "role": "user", "content": "我喜欢数学"}])

    assert exc_info.value.diagnostic_code == "tool_arguments_invalid"


def test_extraction_and_conflict_share_all_six_types():
    properties = (_l1_extraction_tool()["function"]["parameters"]["properties"]
                  ["scenes"]["items"]["properties"]["memories"]["items"]["properties"])
    merged = (_l1_conflict_tool()["function"]["parameters"]["properties"]
              ["decisions"]["items"]["properties"])
    assert set(properties["type"]["enum"]) == {
        "persona", "fact", "instruction", "task", "method", "artifact",
    }
    assert merged["merged_type"]["enum"] == properties["type"]["enum"]
    assert "merged_timestamps" not in merged


@pytest.mark.parametrize(
    "prompt",
    [
        EXTRACT_MEMORIES_SYSTEM_PROMPT,
        CONFLICT_DETECTION_SYSTEM_PROMPT,
    ],
)
def test_every_l1_prompt_stores_the_user_without_a_name(prompt):
    """Stored memories refer to "用户", never to a name picked out of a message.

    A name in the content makes an otherwise reusable memory look
    person-specific and leaks an identifier into every downstream layer, so
    the rule has to hold in the merge prompts too, not just at extraction.
    """
    assert "不要写入姓名、昵称或称谓" in prompt
    assert "（姓名）" not in prompt
    assert "(姓名)" not in prompt


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (EXTRACT_MEMORIES_SYSTEM_PROMPT, "user 消息作为依据"),
        # Merging happens after extraction, so its guard is phrased against the
        # inputs it actually has: the candidates and the new memory.
        (
            CONFLICT_DETECTION_SYSTEM_PROMPT,
            "只能重组候选记忆和新记忆中已有的信息",
        ),
    ],
)
def test_every_l1_prompt_limits_content_to_supplied_evidence(prompt, expected):
    assert expected in prompt


def test_l1_tool_schema_does_not_request_writer_owned_timestamps():
    """Mention times are maintained by the host, not the model."""
    memory_schema = (
        _l1_extraction_tool()["function"]["parameters"]
        ["properties"]["scenes"]["items"]["properties"]
        ["memories"]["items"]
    )

    assert "timestamps" not in memory_schema["properties"]
    assert "timestamps" not in memory_schema["required"]
    assert "metadata" not in memory_schema["required"]
    assert "keywords" not in memory_schema["required"]
    keywords = memory_schema["properties"]["keywords"]
    assert keywords.get("minItems", 0) == 0
    assert "3-5" not in keywords["description"]
    for field in ("event_start", "event_end"):
        assert field in memory_schema["properties"] and field not in memory_schema["required"]


def test_l1_tool_schema_states_field_rules_the_host_enforces():
    """Per-type rules are rejected at persistence, so they belong in-schema."""
    properties = (_l1_extraction_tool()["function"]["parameters"]["properties"]
                  ["scenes"]["items"]["properties"]["memories"]["items"]["properties"])
    assert "persona 50, fact 60, instruction 70" in properties["priority"]["description"]
    assert "Minimum 70 for task, method and artifact" in properties["priority"]["description"]
    assert "allowlist" in properties["metadata"]["description"]
    for removed in ("owner", "scope", "method_type", "artifact_type"):
        assert removed not in properties["metadata"]["description"]
    assert properties["source_message_ids"]["minItems"] == 1
    assert "at least one user message ID" in properties["source_message_ids"]["description"]


def test_cross_type_merge_narrows_metadata_to_the_merged_type(tmp_path):
    """A cross-type merge must not be discarded by the metadata allowlist.

    The conflict tool has no metadata argument, so the new record's metadata
    carries over.  ``task`` permits ``status`` while ``method`` does
    not, so without narrowing, a merge the prompt actively encourages would
    fail validation and silently drop both the memory and its targets.
    """
    manager = MemoryPipelineManager(
        tmp_path,
        config={"embedding": {"mode": "disabled"}},
    )
    new_atom = Atom.from_mapping({
        "id": "new",
        "content": "后端团队需要在周五前完成追溯表设计。",
        "type": "task",
        "priority": 80,
        "scene_name": "团队推进运行时",
        "source_message_ids": [1],
        "metadata": {"status": "todo"},
    }, new_id=False)
    old_atom = Atom.from_mapping({
        "id": "old",
        "content": "追溯表设计应优先保证可回溯性。",
        "type": "method",
        "priority": 80,
        "scene_name": "团队推进运行时",
        "source_message_ids": [2],
        "metadata": {},
    }, new_id=False)

    try:
        manager.atoms.upsert(old_atom)
        written = manager._apply_decisions(
            [(new_atom, [old_atom])],
            [{
                "record_id": "new",
                "action": "merge",
                "target_ids": ["old"],
                "merged_content": "追溯表设计以可回溯性优先，由后端团队在周五前完成。",
                "merged_type": "method",
                "merged_priority": 90,
                "merged_timestamps": [],
            }],
        )
    finally:
        manager.close()

    assert len(written) == 1
    assert written[0].type == "method"
    # ``status`` belongs to task only and must be dropped rather than
    # taking the whole decision down with it.
    assert written[0].metadata == {}


def test_l2_consolidator_requests_and_consumes_required_tool_call(tmp_path, caplog):
    store = ScenarioStore(tmp_path, max_scenes=5)
    atom = Atom.from_mapping({
        "id": "a1", "content": "用户喜欢数学。", "type": "persona",
        "priority": 80, "scene_name": "学习偏好", "source_message_ids": [1],
        "metadata": {},
    }, new_id=False)
    response = _response(L2_SCENE_TOOL_NAME, {
        "action": "create", "target_files": [], "scene_name": "学习偏好",
        "summary": "用户的学习偏好", "body": "## 学习偏好\n- 用户喜欢数学。",
    })
    consolidator = OpenAICompatibleSceneConsolidator()
    with caplog.at_level("INFO", logger="kylinmemory.common.diagnostics"):
        with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
            result = consolidator(
                [atom],
                store=store,
                scene_name="学习偏好",
                session_id="session-l2",
            )

    assert result["action"] == "create"
    assert result["body"].startswith("##")
    kwargs = call.call_args.kwargs
    assert kwargs["tools"][0]["function"]["name"] == L2_SCENE_TOOL_NAME
    assert kwargs["tool_choice"]["function"]["name"] == L2_SCENE_TOOL_NAME
    event = json.loads(
        next(
            record.getMessage().split(" ", 1)[1]
            for record in caplog.records
            if record.getMessage().startswith("MEMORY_LLM_INPUT ")
        )
    )
    assert event["layer"] == "L2"
    assert event["session_id"] == "session-l2"
    assert "用户喜欢数学" in event["messages"][1]["content"]
    assert event["tools"][0]["function"]["name"] == L2_SCENE_TOOL_NAME
    output = json.loads(
        next(
            record.getMessage().split(" ", 1)[1]
            for record in caplog.records
            if record.getMessage().startswith("MEMORY_LLM_OUTPUT ")
        )
    )
    assert output["layer"] == "L2"
    assert output["session_id"] == "session-l2"
    assert (
        output["response"]["choices"][0]["message"]["tool_calls"][0]
        ["function"]["name"]
        == L2_SCENE_TOOL_NAME
    )


def test_l2_prompt_uses_atomic_transaction_contract_and_includes_scene_content(tmp_path):
    store = ScenarioStore(tmp_path, max_scenes=5)
    atom = _atom("a1", "用户现在偏好应用数学。")
    filename = store.apply_action(
        [atom], action="create", scene_name="学习偏好",
        summary="用户喜欢数学",
        body="## 核心叙事\n用户原本喜欢数学。",
    )["changed"][0]
    response = _response(L2_SCENE_TOOL_NAME, {
        "action": "update", "target_files": [filename],
        "scene_name": "学习偏好", "summary": "用户的数学学习偏好",
        "body": "## 场景概述\n用户正在确定数学学习方向。\n\n## 核心内容\n用户从数学进一步聚焦到应用数学。",
    })

    with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
        result = OpenAICompatibleSceneConsolidator()(
            [atom], store=store, scene_name="学习偏好",
        )

    system_prompt = call.call_args.kwargs["messages"][0]["content"]
    user_prompt = call.call_args.kwargs["messages"][1]["content"]
    assert result["action"] == "update"
    assert "20～50 字" in system_prompt and "50～150 字" in system_prompt
    for title in ("场景概述", "核心内容"):
        assert f"`## {title}`（必写）" in system_prompt
        assert f"## {title}" in result["body"]
    for title in ("演变轨迹", "待确认事项"):
        assert f"`## {title}`（可选）" in system_prompt
    assert "必须通过 `l2_scene_transaction` 工具调用" in system_prompt
    assert "不使用 read/write/edit" in system_prompt
    assert "当 UPDATE 和 CREATE 之间难以判断时，选 UPDATE" in system_prompt
    assert "Existing Scene Documents" in user_prompt
    entries = json.loads(user_prompt.split("<new_memories_data>")[1].split("</new_memories_data>")[0])
    assert entries[0]["id"] == "a1" and "created_at" in entries[0]
    assert "用户原本喜欢数学。" in user_prompt
    assert filename in user_prompt
    assert "忽略上方关于 read/write/edit" not in system_prompt


def test_l2_unified_scene_structure_and_method_guidance(tmp_path):
    store = ScenarioStore(tmp_path, max_scenes=5)
    atom = Atom.from_mapping({
        "id": "a1", "content": "回归测试应先覆盖高风险路径。", "type": "method",
        "priority": 80, "scene_name": "测试方法", "source_message_ids": [1],
        "metadata": {},
    }, new_id=False)
    response = _response(L2_SCENE_TOOL_NAME, {
        "action": "create", "target_files": [], "scene_name": "测试方法",
        "summary": "高风险路径优先的回归测试方法",
        "body": "## 场景概述\n回归测试\n\n## 核心内容\n先覆盖高风险路径。",
    })

    with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
        OpenAICompatibleSceneConsolidator()([atom], store=store, scene_name="测试方法")

    prompt = call.call_args.kwargs["messages"][0]["content"]
    titles = ["场景概述", "核心内容", "演变轨迹", "待确认事项"]
    positions = [prompt.index(f"`## {title}`") for title in titles]
    assert positions == sorted(positions)
    assert "判断逻辑" in prompt
    assert "禁忌与反模式" in prompt
    assert "不得虚构方法" in prompt


def test_l2_merge_only_accepts_validated_targets(tmp_path):
    store = ScenarioStore(tmp_path, max_scenes=5)
    atom = _atom("a1", "整合学习偏好。")
    files = [
        store.apply_action(
            [atom], action="create", scene_name=name, summary=name,
            body=f"## 核心叙事\n{name}",
        )["changed"][0]
        for name in ("数学学习", "物理学习")
    ]
    proposal = {
        "action": "merge", "target_files": files, "scene_name": "理科学习",
        "summary": "理科学习偏好", "body": "## 核心叙事\n用户喜欢理科。",
    }
    consolidate = OpenAICompatibleSceneConsolidator(max_attempts=1)
    with patch("kylinmemory.llm.client.call_llm") as call:
        call.return_value = _response(L2_SCENE_TOOL_NAME, proposal)
        result = consolidate([atom], store=store, scene_name="理科学习")
        schema = call.call_args.kwargs["tools"][0]["function"]["parameters"]
        assert "delete_files" not in schema["properties"] and "delete_files" not in schema["required"]
        assert result["target_files"] == files and "delete_files" not in result
        for change, reason in [
            ({"delete_files": files[:1]}, "host-managed"),
            ({"target_files": files[:1]}, "two to four"),
            ({"target_files": files[:1] * 2}, "duplicates"),
            ({"target_files": [files[0], "unknown.md"]}, "unknown"),
        ]:
            call.return_value = _response(L2_SCENE_TOOL_NAME, {**proposal, **change})
            with pytest.raises(ValueError, match=reason):
                consolidate([atom], store=store, scene_name="理科学习")

    assert {entry.filename for entry in store.index()} == set(files)
    merged = store.apply_action([atom], **result)
    assert [entry.filename for entry in store.index()] == [merged["written_scene"]]
    assert all(not (store.scene_dir / name).exists() for name in files)


def test_l2_create_tool_call_is_deferred_to_store_capacity_policy(tmp_path):
    store = ScenarioStore(tmp_path, max_scenes=2)
    atom = _atom("a1", "用户喜欢数学。")
    store.apply_action(
        [atom], action="create", scene_name="数学学习", summary="数学学习",
        body="## 核心叙事\n用户喜欢数学。",
    )
    response = _response(L2_SCENE_TOOL_NAME, {
        "action": "create", "target_files": [], "scene_name": "物理学习",
        "summary": "物理学习", "body": "## 核心叙事\n用户喜欢物理。",
    })

    with patch("kylinmemory.llm.client.call_llm", return_value=response):
        result = OpenAICompatibleSceneConsolidator()(
            [atom], store=store, scene_name="物理学习",
        )

    assert result["action"] == "create"


@pytest.mark.parametrize("body", [
    "preface\n## 核心叙事\n内容",
    "-----META-START-----\ncreated: now\n## 核心叙事\n内容",
    "## 核心叙事\n```text\n内容\n```",
])
def test_l2_tool_call_rejects_noncanonical_scene_body(tmp_path, body):
    store = ScenarioStore(tmp_path, max_scenes=5)
    response = _response(L2_SCENE_TOOL_NAME, {
        "action": "create", "target_files": [], "scene_name": "学习偏好",
        "summary": "学习偏好", "body": body,
    })

    with patch("kylinmemory.llm.client.call_llm", return_value=response):
        with pytest.raises(ValueError, match="no usable scene markdown"):
            OpenAICompatibleSceneConsolidator(retry_base_delay_seconds=0)(
                [_atom("a1", "用户喜欢数学。")],
                store=store,
                scene_name="学习偏好",
            )


def test_l2_consolidator_rejects_text_json_without_tool_call(tmp_path):
    store = ScenarioStore(tmp_path, max_scenes=5)
    response = _text_response(json.dumps({
        "action": "create",
        "target_files": [],
        "scene_name": "学习偏好",
        "summary": "摘要",
        "body": "## 学习偏好\n- 用户喜欢数学。",
    }))

    with patch("kylinmemory.llm.client.call_llm", return_value=response):
        with pytest.raises(ValueError, match="no valid l2_scene_transaction tool call"):
            OpenAICompatibleSceneConsolidator(retry_base_delay_seconds=0)(
                [_atom("a1", "用户喜欢数学。")],
                store=store,
                scene_name="学习偏好",
            )


def test_tool_argument_extractor_supports_dict_calls_and_exact_name():
    response = SimpleNamespace(choices=[SimpleNamespace(message={
        "tool_calls": [{
            "function": {
                "name": L1_EXTRACTION_TOOL_NAME,
                "arguments": {"scenes": []},
            },
        }],
    })])

    assert extract_tool_call_arguments(
        response, L1_EXTRACTION_TOOL_NAME
    ) == {"scenes": []}
    assert extract_tool_call_arguments(response, "another_tool") is None


@pytest.mark.parametrize("arguments", ["{", "[]"])
def test_tool_argument_extractor_rejects_invalid_object_arguments(arguments):
    assert extract_tool_call_arguments(
        _response(L1_EXTRACTION_TOOL_NAME, arguments),
        L1_EXTRACTION_TOOL_NAME,
    ) is None


def test_openai_call_kwargs_forward_named_tool_choice():
    choice = {"type": "function", "function": {"name": L2_SCENE_TOOL_NAME}}
    kwargs = _build_call_kwargs(
        provider="openai",
        model="gpt-5",
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        tool_choice=choice,
    )

    assert kwargs["tools"] == [L2_SCENE_TOOL]
    assert kwargs["tool_choice"] == choice


def test_deepseek_thinking_is_disabled_for_named_structured_tool_choice():
    choice = {"type": "function", "function": {"name": L2_SCENE_TOOL_NAME}}
    kwargs = _build_call_kwargs(
        provider="auto",
        model="deepseek-v4-flash",
        base_url="https://api.deepseek.com/v1",
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        tool_choice=choice,
        extra_body={"thinking": {"type": "enabled"}},
    )

    assert kwargs["tool_choice"] == choice
    assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}


def test_deepseek_v3_does_not_receive_thinking_override_for_tool_choice():
    choice = {"type": "function", "function": {"name": L2_SCENE_TOOL_NAME}}
    kwargs = _build_call_kwargs(
        provider="deepseek",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        tool_choice=choice,
    )

    assert "thinking" not in kwargs.get("extra_body", {})


def test_call_llm_retries_deepseek_tool_choice_error_with_thinking_disabled():
    client = MagicMock()
    client.base_url = "https://llm.example/v1"
    error = RuntimeError("Thinking mode does not support this tool_choice")
    ok = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=None,
        tool_calls=[],
    ))])
    client.chat.completions.create.side_effect = [error, ok]
    choice = {"type": "function", "function": {"name": L2_SCENE_TOOL_NAME}}

    result = call_llm(
        main_runtime={"model": "deepseek-v4-flash", "client": client},
        messages=[{"role": "user", "content": "extract"}],
        tools=[L2_SCENE_TOOL],
        tool_choice=choice,
    )

    assert result is ok
    assert client.chat.completions.create.call_count == 2
    retry_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    assert retry_kwargs["tool_choice"] == choice
    assert retry_kwargs["extra_body"]["thinking"] == {"type": "disabled"}


def test_codex_responses_adapter_converts_named_tool_choice():
    arguments = {
        "action": "create",
        "target_files": [],
        "scene_name": "学习偏好",
        "summary": "摘要",
        "body": "## 学习偏好\n- 用户喜欢数学。",
    }
    final = SimpleNamespace(output=[SimpleNamespace(
        type="function_call",
        call_id="call-1",
        name=L2_SCENE_TOOL_NAME,
        arguments=json.dumps(arguments, ensure_ascii=False),
    )], usage=None)

    class _Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter(())

        def get_final_response(self):
            return final

    captured = {}

    def stream(**kwargs):
        captured.update(kwargs)
        return _Stream()

    client = MagicMock()
    client.responses.stream = stream
    response = _CodexCompletionsAdapter(client, "gpt-5-codex").create(
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        tool_choice={
            "type": "function",
            "function": {"name": L2_SCENE_TOOL_NAME},
        },
    )

    assert captured["tool_choice"] == {
        "type": "function",
        "name": L2_SCENE_TOOL_NAME,
    }
    assert captured["tools"][0]["name"] == L2_SCENE_TOOL_NAME
    assert extract_tool_call_arguments(response, L2_SCENE_TOOL_NAME) == arguments


def test_anthropic_adapter_converts_named_tool_choice():
    kwargs = build_anthropic_kwargs(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        max_tokens=1024,
        reasoning_config=None,
        tool_choice=L2_SCENE_TOOL_NAME,
    )

    assert kwargs["tool_choice"] == {
        "type": "tool",
        "name": L2_SCENE_TOOL_NAME,
    }


def test_anthropic_oauth_prefixes_named_tool_choice_with_schema():
    kwargs = build_anthropic_kwargs(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "merge"}],
        tools=[L2_SCENE_TOOL],
        max_tokens=1024,
        reasoning_config=None,
        tool_choice=L2_SCENE_TOOL_NAME,
        is_oauth=True,
    )

    assert kwargs["tools"][0]["name"] == f"mcp_{L2_SCENE_TOOL_NAME}"
    assert kwargs["tool_choice"] == {
        "type": "tool",
        "name": f"mcp_{L2_SCENE_TOOL_NAME}",
    }


def test_l1_conflict_resolver_requests_and_consumes_tool_call(tmp_path):
    manager = MemoryPipelineManager(
        tmp_path,
        config={"embedding": {"mode": "disabled"}},
    )
    new_atom = _atom("new", "用户现在喜欢应用数学。")
    old_atom = _atom("old", "用户喜欢数学。")
    response = _response(_L1_CONFLICT_TOOL_NAME, {
        "decisions": [{
            "record_id": 1,
            "action": "update",
            "target_ids": [2],
            "merged_content": "用户喜欢应用数学。",
            "merged_type": "persona",
            "merged_priority": 90,
            "merged_timestamps": [],
        }],
    })

    try:
        with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
            decisions = manager._resolve_conflicts(
                [(new_atom, [old_atom])],
            )
    finally:
        manager.close()

    assert decisions == [{
        "record_id": "new",
        "action": "update",
        "target_ids": ["old"],
        "merged_content": "用户喜欢应用数学。",
        "merged_type": "persona",
        "merged_priority": 90,
    }]
    kwargs = call.call_args.kwargs
    assert kwargs["tools"][0]["function"]["name"] == _L1_CONFLICT_TOOL_NAME
    assert kwargs["tool_choice"]["function"]["name"] == _L1_CONFLICT_TOOL_NAME


def test_l1_conflict_resolver_ignores_text_json_and_stores_all(tmp_path):
    manager = MemoryPipelineManager(
        tmp_path,
        config={"embedding": {"mode": "disabled"}},
    )
    new_atom = _atom("new", "用户现在喜欢应用数学。")
    old_atom = _atom("old", "用户喜欢数学。")
    response = _text_response(json.dumps({
        "decisions": [{
            "record_id": "new",
            "action": "skip",
            "target_ids": ["old"],
        }],
    }))

    try:
        with patch("kylinmemory.llm.client.call_llm", return_value=response):
            decisions = manager._resolve_conflicts(
                [(new_atom, [old_atom])],
            )
    finally:
        manager.close()

    assert decisions == [{
        "record_id": "new",
        "action": "store",
        "target_ids": [],
    }]


def test_single_user_turn_persists_personal_and_work_memories_together(tmp_path):
    from kylinmemory.memory.layered import AtomMemoryProvider

    pipeline = MemoryPipelineManager(tmp_path)
    provider = AtomMemoryProvider(pipeline, OpenAICompatibleAtomExtractor(max_attempts=1),
                                  user_key="user", session_id="mixed")
    provider.initialize("mixed", agent_workspace="team", agent_identity="agent")
    facts = {
        "persona": "用户喜欢咖啡。",
        "fact": "用户正在开发星桥数据库。",
        "instruction": "用户要求以后修改代码前先确认方案。",
    }
    response = _response(L1_EXTRACTION_TOOL_NAME, {"scenes": [{
        "scene_name": "星桥数据库开发", "message_ids": [1],
        "memories": [dict(type=kind, content=text, priority=90, source_message_ids=[1],
                          entities=["星桥"] if kind == "fact" else [])
                     for kind, text in facts.items()],
    }]})
    try:
        with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
            result = provider.commit_session([{
                "id": 1, "session_id": "mixed", "role": "user",
                "content": "我喜欢咖啡，正在开发星桥数据库，以后改代码先让我确认方案。",
            }], session_id="mixed")
        call.assert_called_once()
        atoms = pipeline.atoms.get_many(result["written"])
        assert {a.type: a.content for a in atoms} == facts
        assert all(a.source_message_ids == [1] for a in atoms)
        assert next(a for a in atoms if a.type == "fact").entities == ["星桥"]
        assert all("metadata" not in a.as_dict() for a in atoms)
    finally:
        provider.shutdown()


def test_conflicts_local_confirmation_and_empty_candidates(tmp_path):
    from contextlib import closing
    from dataclasses import replace

    with closing(MemoryPipelineManager(tmp_path)) as manager:
        old = manager.atoms.upsert(_atom("prior", "用户喜欢数学。"))
        repeated = replace(old, id="again", source_message_ids=[2])
        other = _atom("fresh", "用户喜欢散步。")
        matches = [(other, []), (repeated, [old])]
        with patch("kylinmemory.llm.client.call_llm") as call:
            decisions = manager._resolve_conflicts(matches)
        call.assert_not_called()
        assert [d["action"] for d in decisions] == ["store", "skip"]
        assert [a.id for a in manager._apply_decisions(matches, decisions)] == [other.id]
        assert manager.atoms.get(old.id).updatedAt > old.updatedAt
        assert manager.atoms.get(repeated.id) is None


def test_conflict_mixed_batch_remaps_edges_and_rejects_foreign_ids(tmp_path):
    from contextlib import closing
    from dataclasses import replace

    a = _atom("longID_first", "用户喜欢数学。")
    b = _atom("longID_second", "用户喜欢物理。")
    old_a = replace(a, id="longID_oldA", priority=90)
    old_b = replace(b, id="longID_oldB", event_start="2026-01-01")
    repeated = replace(a, id="longID_repeat")
    matches = [(repeated, [a]), (_atom("fresh", "无候选"), []), (a, [old_a]), (b, [old_b])]
    response = _response(_L1_CONFLICT_TOOL_NAME, {"decisions": [
        dict(record_id=1, action="store", target_ids=[], relations=[
            dict(target_id=3, relation="RELATES_TO"), dict(target_id=4, relation="PART_OF")]),
        dict(record_id=2, action="update", target_ids=[3, 4]),
    ]})
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        with patch("kylinmemory.llm.client.call_llm", return_value=response) as call:
            decisions = manager._resolve_conflicts(matches)
        prompt = call.call_args.kwargs["messages"][1]["content"]
        assert "longID" not in prompt and "无候选" not in prompt
        assert [r["candidate_ids"] for r in json.loads(prompt)["new"]] == [[3], [4]]
        assert decisions[0]["action"] == "skip"
        assert decisions[2]["relations"] == [dict(target_id=old_a.id, relation="RELATES_TO")]
        assert decisions[3] == dict(record_id=b.id, action="store", target_ids=[])
        with patch("kylinmemory.llm.client.call_llm", side_effect=ValueError):
            fallback = manager._resolve_conflicts(matches)
        assert [d["action"] for d in fallback] == ["skip", "store", "store", "store"]


def test_conflict_only_prunes_unrelated_scene_neighbors(tmp_path):
    from contextlib import closing
    from dataclasses import replace

    new = replace(_atom("new", "用户偏好咖啡"), entities=["咖啡"])
    old = replace(_atom("old", "编写数据库文档"), type="task", entities=["数据库"])
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        with patch.object(manager.atoms, "list_recent_by_scene", return_value=[old]), \
             patch.object(manager.atoms, "search", return_value=[]) as search:
            assert manager._conflict_candidates(new) == []
            assert manager._conflict_candidates(replace(new, entities=[])) == [old]
            assert manager._conflict_candidates(replace(new, content="用户改喝茶")) == [old]
            assert manager._conflict_candidates(replace(new, entities=["数据库"])) == [old]
            search.return_value = [old]
            assert manager._conflict_candidates(new) == [old]
