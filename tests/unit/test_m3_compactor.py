"""M3 离线白盒：只替换模型边界，真实运行归档、工具、LangGraph 和压测 CLI。"""

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
import pytest

from codesentinel.graph.mvp_graph import MvpDiagnosticGraph
from codesentinel.harness.compactor import (
    CompactorConfig, ContextCompactor, estimate_messages_chars, validate_message_pairing,
)
from codesentinel.harness.protocol import ToolEnvelope
from codesentinel.llm.client import ChatResult, PromptTooLongError

pytestmark = pytest.mark.offline
ROOT = Path(__file__).resolve().parents[2]
PINNED = [{"role": "system", "content": "红线\r\n禁止越界；只认真实证据。"},
          {"role": "system", "content": "输出契约\n所有调用必须配对。"}]


def _call(call_id: str, **args: Any) -> dict[str, Any]:
    """构造可真实执行的只读文件调用，保留任意 ID 以覆盖消毒边界。"""
    return {"id": call_id, "type": "function", "function": {
        "name": "read_workspace_file", "arguments": json.dumps(args or {"path": "evidence.log"})}}


def _block(ids: list[str], contents: list[str] | None = None) -> list[dict[str, Any]]:
    """构造完整 assistant+tools 块，用于审计切口与未读保护。"""
    return [{"role": "assistant", "content": None, "tool_calls": [_call(call_id) for call_id in ids]}] + [
        {"role": "tool", "tool_call_id": call_id,
         "content": contents[index] if contents else ToolEnvelope.success("证据" * 1000).to_json()}
        for index, call_id in enumerate(ids)]


def _compactor(tmp_path: Path, **config: Any) -> ContextCompactor:
    """所有运行文件隔离到 pytest 临时目录，不读凭据或请求网络。"""
    return ContextCompactor(CompactorConfig(**config), tmp_path / ".task_outputs", tmp_path / ".transcripts")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    """读取完整 JSONL，包括中间失败、原始消息与终态记录。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _reply(text: str = "完成", calls: list[dict[str, Any]] | None = None) -> ChatResult:
    """固定模型用量用于验证重试不会重复计入上一轮用量。"""
    return {"assistant": {"role": "assistant", "content": text, "tool_calls": calls or []},
            "finish_reason": "tool_calls" if calls else "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}}


class FakeClient:
    """离线有序模型响应；对每次入参校验配对并保留独立快照。"""

    def __init__(self, replies: list[ChatResult | Exception]) -> None:
        """显式异常序列覆盖摘要失败与原地自愈。"""
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []
        self.options: list[dict[str, Any]] = []

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """真实工具不被模拟；仅模型回复来自可审计脚本。"""
        validate_message_pairing(messages)
        self.requests.append(deepcopy(messages))
        self.options.append({"tools": tools, "temperature": temperature, "max_tokens": max_tokens})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return deepcopy(reply)


@pytest.mark.parametrize("field,value", [
    ("persist_single_chars", 0), ("persist_single_chars", -1), ("persist_single_chars", True),
    ("persist_batch_chars", 29999), ("preview_chars", 0), ("preview_chars", 30000),
    ("snip_trigger_messages", 30), ("snip_target_messages", 3), ("snip_target_messages", 50),
    ("keep_recent_tool_results", 0), ("context_char_limit", 0), ("max_reactive_retries", -1),
    ("preview_chars", 2.5), ("max_reactive_retries", False),
])
def test_config_rejects_invalid_thresholds(field: str, value: Any) -> None:
    """每个阈值关系与整数类型均受强校验保护。"""
    with pytest.raises(ValueError):
        CompactorConfig(**{field: value})


def test_defaults_and_deterministic_estimate() -> None:
    """配置逐项对齐施工单，字符统计与原始 JSON 定义完全一致。"""
    assert list(asdict(CompactorConfig()).values()) == [30000, 120000, 2000, 50, 30, 3, 50000, 1]
    assert estimate_messages_chars(PINNED) == len(json.dumps(PINNED, ensure_ascii=False))
    assert CompactorConfig(max_reactive_retries=0).max_reactive_retries == 0


@pytest.mark.parametrize("messages", [
    [{"role": "tool", "tool_call_id": "orphan", "content": "x"}],
    _block(["x"])[:1] + [{"role": "user", "content": "interrupted"}],
    _block(["x", "y"])[:2],
    _block(["x"]) + [_block(["x"])[1]],
    [{"role": "assistant", "tool_calls": [_call("x"), _call("x")]}],
    [{"role": "assistant", "tool_calls": [_call("")]}],
    _block(["x"])[:1] + [{"role": "assistant", "content": "interrupted"}],
])
def test_pairing_rejects_orphans_partial_duplicate_and_interleaved(messages: list[dict[str, Any]]) -> None:
    """缺配、重复与跨轮穿插必须直接失败，不能靠压缩掩盖非法消息。"""
    with pytest.raises(ValueError):
        validate_message_pairing(messages)


def test_pairing_allows_unexecuted_final_assistant_and_out_of_order_results() -> None:
    """最末待执行 assistant 合法；同组工具允许按不同顺序返回。"""
    validate_message_pairing(PINNED + _block(["x"])[:1])
    block = _block(["x", "y"])
    validate_message_pairing(PINNED + [block[0], block[2], block[1]])
    validate_message_pairing([])


@pytest.mark.parametrize("call_id", ["normal", "../../evil", "CON", "NUL.txt", "a" * 300])
def test_l1_lossless_protocol_and_path_sandbox(tmp_path: Path, call_id: str) -> None:
    """大工具信封零损保存原文（包括 CRLF），非法 ID/session 消毒且无副作用。"""
    compactor = _compactor(tmp_path)
    raw = ToolEnvelope.failure("EXEC_ERROR", "真实失败原因", retry_hint="换路重试", meta={"source": "logs/a"})
    raw = ToolEnvelope(raw.ok, raw.code, "证据\r\n" * 12000, raw.error, raw.retry_hint, raw.meta).to_json()
    messages = deepcopy(PINNED) + _block([call_id], [raw])
    original = deepcopy(messages)
    result, uris = compactor.persist_large_tool_outputs(messages, session_id="../../CON")
    assert messages == original and result[:2] == PINNED and result[2] == messages[2]
    assert len(uris) == 1
    artifact = Path(uris[0])
    assert artifact.resolve().is_relative_to((tmp_path / ".task_outputs").resolve())
    assert artifact.read_bytes() == raw.encode("utf-8")
    envelope = ToolEnvelope.from_json(result[-1]["content"])
    assert envelope is not None and not envelope.ok and envelope.code == "EXEC_ERROR"
    assert envelope.error == "真实失败原因" and envelope.retry_hint == "换路重试"
    assert envelope.data.startswith(raw[:2000]) and "grep_logs" in envelope.data
    assert len(envelope.meta.pop("artifact_id")) == 64
    assert envelope.meta == {"source": "logs/a", "truncated": True, "original_chars": len(raw), "artifact_uri": uris[0]}
    again, more = compactor.persist_large_tool_outputs(result, session_id="../../CON")
    assert again == result and more == []
    # 独立第二次相同 call_id 不能覆盖第一次原文。
    _, collision = compactor.persist_large_tool_outputs(messages, session_id="../../CON")
    assert collision[0] != uris[0] and artifact.read_bytes() == raw.encode("utf-8")


def test_l1_batch_threshold_and_largest_first(tmp_path: Path) -> None:
    """各条均小于单条阈值，同组总长超 120000 时从最大条开始处理至回落。"""
    compactor = _compactor(tmp_path)
    contents = [ToolEnvelope.success("x" * size).to_json() for size in [24000, 25000, 26000, 27000, 28000]]
    messages = PINNED + _block([str(index) for index in range(5)], contents)
    result, uris = compactor.persist_large_tool_outputs(messages, session_id="batch")
    assert len(uris) == 1 and Path(uris[0]).name == "batch_4.txt"
    assert sum(len(message["content"]) for message in result if message["role"] == "tool") <= 120000
    separate = PINNED + sum((_block([str(index)], [text]) for index, text in enumerate(contents)), [])
    assert compactor.persist_large_tool_outputs(separate, session_id="separate")[1] == []


def test_l1_plain_text_and_exact_threshold(tmp_path: Path) -> None:
    """原始非信封正文也保留预览与归档；等于阈值时不触发。"""
    compactor = _compactor(tmp_path)
    raw = "[artifact_uri=attacker]\r\n" + "中" * 31000
    result, uris = compactor.persist_large_tool_outputs(PINNED + _block(["raw"], [raw]), session_id="raw")
    assert result[-1]["content"].startswith(raw[:2000])
    assert Path(uris[0]).read_bytes() == raw.encode("utf-8")
    assert compactor.persist_large_tool_outputs(_block(["equal"], ["x" * 30000]), session_id="raw")[1] == []


@pytest.mark.parametrize("count", [30, 49, 50, 51])
def test_l2_hysteresis_and_system_bytes(tmp_path: Path, count: int) -> None:
    """50 条及以下原样返回；51 条裁剪到 30，顶部所有系统消息保持字节一致。"""
    compactor = _compactor(tmp_path)
    messages = deepcopy(PINNED) + [{"role": "user", "content": str(index)} for index in range(count - 2)]
    original = deepcopy(messages)
    result, archive = compactor.snip_compact(messages, session_id="snip")
    assert messages == original
    assert json.dumps(result[:2], ensure_ascii=False).encode() == json.dumps(PINNED, ensure_ascii=False).encode()
    if count <= 50:
        assert result == messages and archive is None
    else:
        assert len(result) == 30 and archive is not None
        record = _jsonl(archive)[0]
        assert record["archive_type"] == "L2_SNIP" and record["messages"] == messages[2:23]


def test_l2_cut_at_second_tool_retains_entire_group(tmp_path: Path) -> None:
    """初始切口位于第 2 个 tool，向前吸附保住整组；配对优先时目标条数为软界。"""
    compactor = _compactor(tmp_path)
    prefix = [{"role": "user", "content": str(index)} for index in range(22)]
    group = _block(["first", "second", "third"])
    suffix = [{"role": "user", "content": "tail"} for _ in range(26)]
    messages = PINNED + prefix + group + suffix
    assert messages[len(messages) - 28]["tool_call_id"] == "second"
    result, archive = compactor.snip_compact(messages, session_id="aligned")
    assert result == PINNED + group + suffix
    validate_message_pairing(result)
    assert archive is not None and _jsonl(archive)[0]["messages"] == prefix


@pytest.mark.parametrize("has_after", [False, True])
def test_l2_giant_35_tool_group_never_produces_orphans(tmp_path: Path, has_after: bool) -> None:
    """唯一巨型组没有安全后边界时放弃裁剪，有边界时整组归档而非切半。"""
    compactor = _compactor(tmp_path, snip_trigger_messages=31)
    group = _block([f"call{index}" for index in range(35)])
    messages = PINNED + group + ([{"role": "assistant", "content": "已读"}] if has_after else [])
    result, archive = compactor.snip_compact(messages, session_id="giant")
    validate_message_pairing(result)
    assert result == (PINNED + [messages[-1]] if has_after else messages)
    assert (archive is not None) == has_after


def test_l3_unseen_recent_three_and_protocol(tmp_path: Path) -> None:
    """五条已读中只折叠最早两条；最近三条和当前两条未读结果逐字不变。"""
    compactor = _compactor(tmp_path, context_char_limit=100)
    messages = deepcopy(PINNED)
    for index in range(5):
        messages += _block([f"seen{index}"])
    messages += _block(["unseen1", "unseen2"])
    original = deepcopy(messages)
    result, count = compactor.micro_compact(messages)
    assert messages == original and count == 2
    for before, after in zip(messages, result, strict=True):
        if before.get("tool_call_id") in {"seen0", "seen1"}:
            envelope = ToolEnvelope.from_json(after["content"])
            assert envelope is not None and envelope.meta["micro_compacted"]
            assert "旧工具结果已折叠" in envelope.data
        else:
            assert after == before
    assert compactor.micro_compact(result)[1] == 0
    validate_message_pairing(result)


def test_l3_plain_text_no_assistant_and_under_budget(tmp_path: Path) -> None:
    """无 assistant 时工具一律未读；预算内不折叠，普通文本也支持幂等占位。"""
    compactor = _compactor(tmp_path, context_char_limit=100)
    no_assistant = [_block(["x"], ["raw" * 1000])[1]]
    assert compactor.micro_compact(no_assistant) == (no_assistant, 0)
    messages = sum((_block([str(index)], ["raw" * 1000]) for index in range(5)), []) + [{"role": "assistant", "content": "已读"}]
    result, count = compactor.micro_compact(messages)
    assert count == 2 and result[1]["content"].startswith("[旧工具结果已折叠:")
    assert _compactor(tmp_path).micro_compact(PINNED) == (PINNED, 0)


@pytest.mark.parametrize("error", [None, RuntimeError("摘要服务失败"), PromptTooLongError("摘要也超窗")])
async def test_l4_summary_archive_and_failure_fallback(tmp_path: Path, error: Exception | None) -> None:
    """中间轨迹先归档；无工具摘要请求失败时落盘原因并降级，系统和未读尾部不变。"""
    compactor = _compactor(tmp_path, context_char_limit=100)
    client = FakeClient([error if error is not None else _reply("已核实 evidence.log:1；尚需继续查证。")])
    compactor._llm_client = client
    middle = [{"role": "user", "content": "核对 evidence.log"}] + _block(["old"])
    tail = _block(["unseen1", "unseen2"])
    messages = deepcopy(PINNED) + middle + tail
    original = deepcopy(messages)
    result, archive = await compactor.auto_compact(messages, session_id="summary")
    assert messages == original and result[:2] == PINNED and result[-3:] == tail
    assert result[2]["role"] == "user" and "reference only" in result[2]["content"]
    assert archive is not None
    records = _jsonl(archive)
    assert records[0]["archive_type"] == "L4_SUMMARY" and records[0]["messages"] == middle
    assert client.options == [{"tools": None, "temperature": 0.0, "max_tokens": 1024}]
    assert records[1]["stage"] == "COMPACT" and records[1]["is_error"] == (error is not None)
    if error is not None:
        assert records[1]["detail"]["error"] == str(error)
        assert "用户原始目标摘录" in result[2]["content"]
    validate_message_pairing(result)


async def test_l4_force_no_middle_and_all_system_protection(tmp_path: Path) -> None:
    """常规预算内跳过，force 才摘要；没有中间历史或中部系统红线时不删除。"""
    compactor = _compactor(tmp_path)
    messages = PINNED + [{"role": "user", "content": "goal"}, {"role": "assistant", "content": "tail"}]
    assert await compactor.auto_compact(messages, session_id="force") == (messages, None)
    assert (await compactor.auto_compact(messages, session_id="force", force=True))[1] is not None
    for special in (PINNED, PINNED + _block(["only"]), messages[:3] + [PINNED[0]] + messages[3:]):
        assert await compactor.auto_compact(special, session_id="safe", force=True) == (special, None)


async def test_pipeline_stage_order_and_micro_original_archive(tmp_path: Path) -> None:
    """四级按固定次序触发，L3 在被 L4 替换前也完整保留原始消息。"""
    compactor = _compactor(tmp_path, context_char_limit=1000)
    messages = PINNED + [{"role": "user", "content": "目标"}] * 40
    messages += sum((_block([str(index)], [ToolEnvelope.success("x" * 35000).to_json()]) for index in range(8)), [])
    original = deepcopy(messages)
    outcome = await compactor.compact(messages, session_id="pipeline")
    assert messages == original
    assert outcome.stages_applied == ("L1_PERSIST", "L2_SNIP", "L3_MICRO", "L4_SUMMARY")
    assert outcome.compacted and outcome.chars_before == estimate_messages_chars(messages)
    assert outcome.chars_after == estimate_messages_chars(outcome.messages)
    assert outcome.messages_before == len(messages) and outcome.messages_after == len(outcome.messages)
    assert outcome.archive_path is not None
    assert [record["archive_type"] for record in _jsonl(Path(outcome.archive_path))] == ["L2_SNIP", "L3_MICRO", "L4_SUMMARY"]
    assert outcome.messages[:2] == PINNED


async def test_reactive_tail_persistence_and_unshrinkable_system(tmp_path: Path) -> None:
    """单条巨型用户尾部自愈时落盘预览，系统本身巨大时仍逐字保留并有界返回。"""
    compactor = _compactor(tmp_path, context_char_limit=6000)
    content = "用户原文\r\n" * 10000
    messages = PINNED + [{"role": "user", "content": content}]
    result = await compactor.reactive_compact(messages, session_id="tail")
    assert result.messages[:2] == PINNED and result.chars_after < 6000
    assert result.stages_applied == ("REACTIVE_TAIL_PERSIST",)
    assert Path(result.persisted_uris[0]).read_bytes() == content.encode("utf-8")
    giant = [{"role": "system", "content": "immutable" * 10000}]
    outcome = await compactor.reactive_compact(giant, session_id="system")
    assert outcome.messages == giant and outcome.chars_after > 6000 and not outcome.compacted


@pytest.mark.parametrize("fail_twice", [False, True])
@pytest.mark.parametrize("retry_limit", [0, 1, 5])
async def test_graph_reactive_retry_cap_and_full_failure_trace(tmp_path: Path, fail_twice: bool, retry_limit: int) -> None:
    """配置再高仍单轮最多额外请求一次；零配置关闭重试，每个失败请求保留原文。"""
    compactor = _compactor(tmp_path, max_reactive_retries=retry_limit)
    replies = [PromptTooLongError("first overflow"), PromptTooLongError("second overflow") if fail_twice else _reply()]
    client = FakeClient(replies)
    result = await MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / ".transcripts", compactor=compactor).arun(
        "背景" * 40000, session_id="retry")
    expected_requests = 1 if retry_limit == 0 else 2
    assert len(client.requests) == expected_requests
    success = retry_limit > 0 and not fail_twice
    assert result.status == ("COMPLETED" if success else "ERROR")
    assert result.state["last_error"] == ("" if success else "PROMPT_TOO_LONG")
    compact_spans = [span for span in result.trace_spans if span.action_name == "reactive_compact"]
    assert len(compact_spans) == int(retry_limit > 0)
    records = _jsonl(result.transcript_path)
    failure_records = [record for record in records if record.get("stage") == "WORKER_LLM" and record["is_error"]]
    assert len(failure_records) == (1 if success else expected_requests)
    assert failure_records[0]["detail"]["request_messages"] == client.requests[0]
    assert records[-1]["meta"]["version"] == "v0.3"
    assert records[-1]["meta"]["context_compacted"] == (retry_limit > 0)
    assert result.state["prompt_tokens"] == (3 if success else 0)


async def test_graph_proactive_actual_file_and_default_none(tmp_path: Path) -> None:
    """真实大日志只读工具触发常规压缩，默认图仍无压缩且超窗不重试。"""
    (tmp_path / "evidence.log").write_text("ERROR evidence\n" + "x" * 35000, encoding="utf-8")
    client = FakeClient([_reply(calls=[_call("real")]), _reply("evidence.log:1: ERROR evidence")])
    result = await MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / "traces", compactor=_compactor(tmp_path)).arun("查真实日志")
    assert result.status == "COMPLETED" and len(client.requests) == 2
    tool = ToolEnvelope.from_json(client.requests[1][-1]["content"])
    assert tool is not None and tool.meta["truncated"]
    assert any(span.action_name == "inject_and_compact_node" for span in result.trace_spans)
    assert "x" * 35000 in result.transcript_path.read_text(encoding="utf-8")
    plain = FakeClient([PromptTooLongError("no compactor")])
    default = await MvpDiagnosticGraph(plain, tmp_path, transcripts_dir=tmp_path / "traces").arun("默认图")
    assert default.status == "ERROR" and len(plain.requests) == 1
    assert not any(span.stage == "COMPACT" for span in default.trace_spans)
    assert _jsonl(default.transcript_path)[-1]["meta"]["version"] == "v0.1"


async def test_graph_compactor_exception_keeps_precompact_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """归档权限等压缩异常必须在 COMPACT 和终态留痕，不能丢弃原始消息。"""
    compactor = _compactor(tmp_path)

    async def fail(messages: list[dict[str, Any]], *, session_id: str) -> Any:
        """注入持久化边界错误，不创建虚假的成功归档。"""
        raise PermissionError("archive is read-only")

    monkeypatch.setattr(compactor, "compact", fail)
    result = await MvpDiagnosticGraph(FakeClient([]), tmp_path, transcripts_dir=tmp_path / "traces", compactor=compactor).arun("原始目标")
    assert result.status == "ERROR" and result.state["last_error"] == "PermissionError"
    assert result.state["messages"][-1]["content"] == "原始目标"
    assert any(span.stage == "COMPACT" and span.is_error for span in result.trace_spans)


def test_l3_preserves_failure_fields_and_existing_artifact(tmp_path: Path) -> None:
    """折叠失败结果时保留错误码、换路提示和已有证据 URI，不能把失败变成成功。"""
    compactor = _compactor(tmp_path, context_char_limit=100)
    raw = ToolEnvelope(False, "CIRCUIT_OPEN", "旧证据" * 1000, "连续失败已熔断", "更换查询路径",
                       {"artifact_uri": "saved.txt", "source": "real.log"}).to_json()
    messages = _block(["failed"], [raw])
    messages += sum((_block([str(index)]) for index in range(4)), []) + [{"role": "assistant", "content": "已读"}]
    result, _ = compactor.micro_compact(messages)
    envelope = ToolEnvelope.from_json(result[1]["content"])
    assert envelope is not None and not envelope.ok and envelope.code == "CIRCUIT_OPEN"
    assert envelope.error == "连续失败已熔断" and envelope.retry_hint == "更换查询路径"
    assert envelope.meta["artifact_uri"] == "saved.txt" and envelope.meta["source"] == "real.log"


async def test_l4_rejects_summary_tool_calls_and_preserves_pending_tail(tmp_path: Path) -> None:
    """摘要返回工具调用必须降级，不能执行；尾部尚未执行的调用声明保持原样。"""
    compactor = _compactor(tmp_path)
    client = FakeClient([_reply(calls=[_call("forbidden-summary-tool")])])
    compactor._llm_client = client
    pending = _block(["pending"])[:1]
    messages = PINNED + [{"role": "user", "content": "原始目标"}] + _block(["read"]) + pending
    result, archive = await compactor.auto_compact(messages, session_id="pending", force=True)
    assert result[-1:] == pending and result[:2] == PINNED
    assert "用户原始目标摘录" in result[2]["content"]
    assert archive is not None and _jsonl(archive)[1]["is_error"]
    validate_message_pairing(result)


async def test_reactive_reuses_artifact_instead_of_persisting_preview(tmp_path: Path) -> None:
    """L1 后尾部仍超窗时只缩短预览，不能把预览再次落盘冒充原始证据。"""
    compactor = _compactor(tmp_path, context_char_limit=1800)
    raw = ToolEnvelope.success("真实原文\r\n" * 7000).to_json()
    messages = PINNED + _block(["large-tail"], [raw])
    outcome = await compactor.reactive_compact(messages, session_id="reuse")
    assert len(outcome.persisted_uris) == 1 and outcome.chars_after <= 1800
    assert Path(outcome.persisted_uris[0]).read_bytes() == raw.encode("utf-8")
    assert outcome.stages_applied == ("L1_PERSIST", "REACTIVE_TAIL_PERSIST")
    envelope = ToolEnvelope.from_json(outcome.messages[-1]["content"])
    assert envelope is not None and envelope.meta["original_chars"] == len(raw)
    validate_message_pairing(outcome.messages)


async def test_graph_reactive_budget_resets_each_logical_turn(tmp_path: Path) -> None:
    """每轮各允许一次自愈；新轮次重新计数，同时保留真实工具执行与累计用量。"""
    (tmp_path / "evidence.log").write_text("ERROR evidence\n", encoding="utf-8")
    client = FakeClient([PromptTooLongError("turn one"), _reply(calls=[_call("real")]),
                         PromptTooLongError("turn two"), _reply()])
    result = await MvpDiagnosticGraph(
        client, tmp_path, transcripts_dir=tmp_path / "traces", max_turns=2, compactor=_compactor(tmp_path),
    ).arun("读取日志证据")
    assert result.status == "COMPLETED" and len(client.requests) == 4
    assert sum(span.action_name == "reactive_compact" for span in result.trace_spans) == 2
    assert result.state["prompt_tokens"] == 6 and result.state["completion_tokens"] == 10
    assert result.state["turn_index"] == 2
    validate_message_pairing(result.state["messages"])


async def test_graph_long_run_reducer_snips_without_recursion_overflow(tmp_path: Path) -> None:
    """31 个 LLM 轮次真实过图，裁剪覆写确实变短，新增节点有充足递归余量。"""
    (tmp_path / "evidence.log").write_text("ERROR real evidence\n", encoding="utf-8")
    client = FakeClient([_reply(calls=[_call(f"turn-{index}")]) for index in range(30)] + [_reply()])
    result = await MvpDiagnosticGraph(
        client, tmp_path, transcripts_dir=tmp_path / "traces", max_turns=31, compactor=_compactor(tmp_path),
    ).arun("持续读取同一真实日志以验证状态覆写")
    assert result.status == "COMPLETED" and len(client.requests) == 31
    assert any("L2_SNIP" in span.detail.get("stages_applied", []) for span in result.trace_spans)
    assert len(result.state["messages"]) < 63
    validate_message_pairing(result.state["messages"])


async def test_60_round_stress_integration(tmp_path: Path) -> None:
    """复用真实 60 轮压测，验证上下文受控、滞回、配对、系统保护和自愈专项。"""
    spec = importlib.util.spec_from_file_location("m3_eval", ROOT / "eval/run_m3_compactor_eval.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = await module.run_stress(tmp_path)
    assert report["turns"] == 60 and report["raw_tool_chars"] > 2100000
    assert report["peak_context_chars"] <= 50000 and report["persisted_files"] == 60
    assert report["stage_counts"]["L2_SNIP"] > 0 and report["micro_folded_results"] > 0
    assert report["hysteresis_violations"] == report["unseen_violations"] == 0
    assert report["pairing_violations"] == report["system_mutations"] == 0
    assert report["reactive"]["passed"]


def test_baseline_offline_cli_real_tools_and_truthful_tokens(tmp_path: Path) -> None:
    """真实子进程跑六题，压缩后精确检索隐藏行，知识缺失与早停仍记 Bad Case。"""
    output = tmp_path / "m3_report.json"
    process = subprocess.run(
        [sys.executable, str(ROOT / "eval/run_m3_compactor_eval.py"), "--mode", "baseline-offline",
         "--output", str(output), "--runtime-dir", str(tmp_path / "runtime")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["pipeline_ok"] and report["metrics"]["passed"] == 4
    assert report["metrics"]["protocol_compliance_rate"] == 1
    assert report["metrics"]["token_source"] == "offline_character_estimate"
    large = report["results"][3]
    assert large["passed"] and large["context_compacted"] and large["max_request_context_chars"] < 10000
    assert "SLOW_SQL_HIDDEN" in large["final_answer"]
    assert all(not row["passed"] for row in report["results"][4:])


def test_artifact_session_ownership_and_bounds(tmp_path: Path) -> None:
    """会话归属精确匹配；文件名、伪造标识、内容替换和无限切片均不能越权。"""
    compactor = _compactor(tmp_path)
    text = "第一行\n匹配" + "x" * 34000 + "行尾\n第三行"
    result, paths = compactor.persist_large_tool_outputs(
        _block(["a"], [ToolEnvelope.success(text).to_json()]), session_id="first_child")
    identifier = ToolEnvelope.from_json(result[-1]["content"]).meta["artifact_id"]
    for session, key in [("first", identifier), ("other", identifier), ("first_child", paths[0]), ("first_child", "../")]:
        with pytest.raises(PermissionError):
            compactor.read_artifact_slice(session, key)
    for opts in [{"start_line": 0}, {"end_line": -1}, {"pattern": ""}, {"offset": -1}, {"limit": 4001}]:
        with pytest.raises(ValueError):
            compactor.read_artifact_slice("first_child", identifier, **opts)
    page = ToolEnvelope.from_json(compactor.read_artifact_slice("first_child", identifier, 2, 2, "匹配", 34002, 2))
    assert page.data == "行尾" and page.meta["next_offset"] == 34004
    Path(paths[0]).write_text("changed", encoding="utf-8")
    with pytest.raises(PermissionError):
        compactor.read_artifact_slice("first_child", identifier)
