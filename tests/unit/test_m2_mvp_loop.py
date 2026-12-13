"""M2 离线白盒：Fake 只替换模型/PG 边界，原生图、文件、Git 与协议逻辑真实执行。"""

import asyncio
from contextlib import AbstractAsyncContextManager
from copy import deepcopy
import hashlib
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
from typing import Any

from langgraph.graph import END, START, StateGraph
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
import pytest

from codesentinel.graph.mvp_graph import MvpDiagnosticGraph, MvpRunResult
from codesentinel.graph.mvp_tools import build_mvp_tool_bundle
from codesentinel.graph.state import CodeSentinelState, replace_messages
from codesentinel.harness.circuit_breaker import ToolCircuitBreaker
from codesentinel.harness.hooks import HookBus
from codesentinel.harness.protocol import (
    DEFAULT_L1_IMMUTABLE_BOUNDARY, LayeredSystemPrompt, ToolEnvelope,
    execute_tool_call_with_envelope, execute_tool_calls_with_envelope,
)
from codesentinel.harness.security import build_default_security_hooks
from codesentinel.harness.trace import TraceRecorder
import codesentinel.harness.trace as trace_module
from codesentinel.llm.client import ChatResult, PromptTooLongError

pytestmark = pytest.mark.offline
ROOT = Path(__file__).resolve().parents[2]


def _call(name: str = "read_workspace_file", args: Any = None, call_id: str = "call-original") -> dict[str, Any]:
    """构造真实 Tool Calling 形状，保留字符串以覆盖非法 JSON。"""
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": args if isinstance(args, str) else json.dumps(args or {})
    }}


def _reply(text: str | None = None, calls: list[dict[str, Any]] | None = None) -> ChatResult:
    """复用 M0 返回类型和固定用量，空 tool_calls 故意保留以验证兼容历史。"""
    return {
        "assistant": {"role": "assistant", "content": text, "tool_calls": calls or []},
        "finish_reason": "tool_calls" if calls else "stop",
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }


class FakeClient:
    """仅限离线测试的有序模型脚本，同时审计每次发给模型的工具配对。"""

    def __init__(self, replies: list[ChatResult | Exception]) -> None:
        """复制结果，不持有调用方消息栈。"""
        self.replies = deepcopy(replies)
        self.requests: list[list[dict[str, Any]]] = []

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """验证历史配对并返回脚本结果；脚本耗尽代表错误的额外调用。"""
        _assert_pairs(messages)
        self.requests.append(deepcopy(messages))
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _assert_pairs(messages: list[dict[str, Any]]) -> None:
    """每组 assistant 调用之后必须有全部同 ID tool 结果，不允许跨轮悬空。"""
    pending: list[str] = []
    for message in messages:
        if message["role"] == "assistant":
            assert not pending
            assert message.get("tool_calls") != []
            pending = [call["id"] for call in message.get("tool_calls", [])]
        elif message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
    assert not pending


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """实际读取完整 JSONL，任何损坏行都使测试失败。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("code", ["OK", "INVALID_ARGS", "SECURITY_BLOCKED", "CIRCUIT_OPEN", "NOT_FOUND", "EXEC_ERROR"])
def test_envelope_six_status_roundtrip(code: Any) -> None:
    """六种状态无损往返，Unicode 数据与重试提示保持原样。"""
    envelope = (ToolEnvelope.success({"证据": [1, "line"]}, meta={"duration_ms": 2})
                if code == "OK" else ToolEnvelope.failure(code, "失败", retry_hint="换路", meta={"x": 1}))
    parsed = ToolEnvelope.from_json(envelope.to_json())
    assert parsed == envelope
    assert set(json.loads(envelope.to_json())) == {"ok", "code", "data", "error", "retry_hint", "meta"}


@pytest.mark.parametrize("raw", ["not json", "[]", '{"ok":true}', '{"ok":true,"code":"EXEC_ERROR","data":null,"error":"","retry_hint":"","meta":{}}'])
def test_invalid_envelope_not_reused(raw: str) -> None:
    """普通 JSON 或矛盾状态不能被误当成成功工具协议。"""
    assert ToolEnvelope.from_json(raw) is None


def test_prompt_l1_locked_at_top_and_nonempty() -> None:
    """L1 永远置顶，动态技能和知识块不能覆盖安全段落。"""
    prompt = LayeredSystemPrompt(DEFAULT_L1_IMMUTABLE_BOUNDARY, "SKILL_INDEX", "DYNAMIC_REFERENCE")
    rendered = prompt.render()
    assert rendered.startswith(DEFAULT_L1_IMMUTABLE_BOUNDARY)
    assert rendered.index("SKILL_INDEX") < rendered.index("DYNAMIC_REFERENCE")
    with pytest.raises(ValueError):
        LayeredSystemPrompt(" \n", "catalog")
    assert ToolEnvelope.success(1).meta is not ToolEnvelope.success(2).meta
    with pytest.raises(ValueError):
        ToolEnvelope.failure("OK", "contradiction")


async def test_envelope_dispatch_all_errors_pair_and_post_metadata(tmp_path: Path) -> None:
    """参数、未知、安全和 handler 异常均配对回填；Post 用结构化状态跟踪业务失败。"""
    bus = build_default_security_hooks(tmp_path)
    posts: list[dict[str, Any]] = []

    def observe(**kwargs: Any) -> None:
        """收集实际执行后的信封状态。"""
        posts.append(kwargs)

    def normal(args: dict[str, Any]) -> str:
        """普通字符串包装成成功信封。"""
        return "真实执行成功"

    async def wrapped(args: dict[str, Any]) -> str:
        """已信封化的业务失败必须被识别为 is_error。"""
        return ToolEnvelope.failure("EXEC_ERROR", "业务失败", retry_hint="改路径").to_json()

    def raises(args: dict[str, Any]) -> str:
        """工具异常由执行器映射。"""
        raise FileNotFoundError("missing")

    bus.register("PostToolUse", observe)
    calls = [
        _call("normal", "{", "invalid"), _call("normal", "[]", "not-object"),
        _call("unknown", {}, "unknown"), _call("normal", {"path": ".env"}, "security"),
        _call("raises", {}, "exception"), _call("normal", {}, "success"),
        _call("wrapped", {}, "wrapped"),
    ]
    outputs = await execute_tool_calls_with_envelope(
        calls, {"normal": normal, "raises": raises, "wrapped": wrapped}, bus
    )
    assert [envelope.code for _, envelope in outputs] == [
        "INVALID_ARGS", "INVALID_ARGS", "NOT_FOUND", "SECURITY_BLOCKED", "EXEC_ERROR", "OK", "EXEC_ERROR"
    ]
    for call, (message, envelope) in zip(calls, outputs, strict=True):
        assert message["tool_call_id"] == call["id"] and message["role"] == "tool"
        assert ToolEnvelope.from_json(message["content"]) == envelope
        assert envelope.meta["duration_ms"] >= 0
    assert outputs[0][1].retry_hint == "请修正为合法的 JSON 对象参数后重试"
    assert [entry["is_error"] for entry in posts] == [True, False, True]
    assert [entry["envelope_code"] for entry in posts] == ["EXEC_ERROR", "OK", "EXEC_ERROR"]


async def test_circuit_block_preserves_id_and_does_not_call_handler() -> None:
    """前两次业务失败后熔断，第三次仍有同 ID JSON 回填且 handler 总共只执行两次。"""
    bus = HookBus()
    breaker = ToolCircuitBreaker()
    breaker.attach_to(bus)
    breaker.attach_to(bus)
    calls = 0

    def fail(args: dict[str, Any]) -> str:
        """模拟一个真实执行后返回错误信封的工具。"""
        nonlocal calls
        calls += 1
        return ToolEnvelope.failure("EXEC_ERROR", "offline failure").to_json()

    results = []
    for index in range(3):
        message, envelope = await execute_tool_call_with_envelope(
            _call("fail", {"b": 2, "a": 1}, f"id-{index}"), {"fail": fail}, bus
        )
        assert message["tool_call_id"] == f"id-{index}"
        results.append(envelope)
    assert [result.code for result in results] == ["EXEC_ERROR", "EXEC_ERROR", "CIRCUIT_OPEN"]
    assert calls == 2 and breaker.open_count == 1
    assert "更换" in results[-1].retry_hint
    assert bus.list_hooks("PreToolUse") == ["circuit_breaker"]


def test_circuit_different_args_threshold_success_reset_and_canonical_key() -> None:
    """不同参数三次失败按工具熔断；成功清零本签名与工具计数；字典顺序不影响签名。"""
    breaker = ToolCircuitBreaker()
    assert breaker._normalize_args_key("x", {"a": 1, "b": {"z": 2}}) == breaker._normalize_args_key("x", {"b": {"z": 2}, "a": 1})
    for value in (1, 2, 3):
        assert breaker.check_before_call("x", {"v": value}) is None
        breaker.record_outcome("x", {"v": value}, is_error=True)
    assert "[CIRCUIT_OPEN]" in (breaker.check_before_call("x", {"v": 9}) or "")
    breaker.record_outcome("x", {"v": 3}, is_error=False)
    assert breaker.check_before_call("x", {"v": 3}) is None
    assert breaker._tool_failures["x"] == 0
    assert breaker._args_failures[breaker._normalize_args_key("x", {"v": 3})] == 0
    breaker.reset()
    assert breaker._args_failures == {} and breaker._tool_failures == {} and breaker.open_count == 0


@pytest.mark.parametrize("args", [(0, 3), (2, 0), (-1, 3), (True, 3), (2.5, 3)])
def test_circuit_positive_integer_thresholds(args: Any) -> None:
    """无效阈值不能解除硬保护。"""
    with pytest.raises(ValueError):
        ToolCircuitBreaker(*args)


def test_circuit_signature_stable_across_processes(tmp_path: Path) -> None:
    """两个真实进程使用不同 hash seed，结果仍等于规范 JSON 的 SHA-256。"""
    script = ("from codesentinel.harness.circuit_breaker import ToolCircuitBreaker;"
              "print(ToolCircuitBreaker()._normalize_args_key('read', {'b':2,'a':'中文'}))")
    outputs = []
    for seed in ("11", "97"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "src")}
        outputs.append(subprocess.run(
            [sys.executable, "-c", script], cwd=tmp_path, env=environment,
            capture_output=True, text=True, encoding="utf-8", check=True, timeout=30,
        ).stdout.strip())
    expected = hashlib.sha256(("read|" + json.dumps({"a": "中文", "b": 2}, sort_keys=True, ensure_ascii=True)).encode()).hexdigest()
    assert outputs == [expected, expected]


async def test_replace_messages_in_real_compiled_langgraph() -> None:
    """真实编译图返回精简历史后必须覆盖为一条，不能追加成三条。"""
    original = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "old"}]
    incoming = [{"role": "system", "content": "kept"}]
    assert replace_messages(original, incoming) == incoming
    assert replace_messages(original, incoming) is not incoming

    def shorten(state: CodeSentinelState) -> dict[str, Any]:
        """此节点只验证覆写语义，不实现生产压缩。"""
        return {"messages": incoming}

    graph = StateGraph(CodeSentinelState)
    graph.add_node("shorten", shorten)
    graph.add_edge(START, "shorten")
    graph.add_edge("shorten", END)
    state = await graph.compile().ainvoke({"messages": original})
    assert state["messages"] == incoming
    assert len(state["messages"]) == 1


def test_trace_immediate_jsonl_full_snapshot_and_copy(tmp_path: Path) -> None:
    """Span 实时追加，八万字符消息不截断，调用方修改 detail 不污染历史。"""
    recorder = TraceRecorder("safe-session", tmp_path)
    detail = {"nested": {"value": "original"}}
    span = recorder.record_span(1, "WORKER_LLM", "call", duration_ms=3, token_delta=8, detail=detail)
    detail["nested"]["value"] = "mutated"
    assert _read_jsonl(recorder.transcript_path)[0]["detail"]["nested"]["value"] == "original"
    assert span.created_at.endswith("+00:00")
    large = "x" * 81920
    recorder.save_transcript_snapshot(status="ERROR", messages=[{"role": "user", "content": large}], error="failure")
    records = _read_jsonl(recorder.transcript_path)
    assert records[-1]["messages"][0]["content"] == large
    assert records[-1]["error"] == "failure"
    external = recorder.spans
    external[0].detail.clear()
    assert recorder.spans[0].detail == {"nested": {"value": "original"}}


@pytest.mark.parametrize("session_id", ["../escape", "", "CON", "a/b", "x" * 65])
def test_trace_session_path_guard(session_id: str, tmp_path: Path) -> None:
    """归档文件名不能被会话 ID 变成越界路径或 Windows 设备。"""
    with pytest.raises(ValueError):
        TraceRecorder(session_id, tmp_path)


async def test_trace_postgres_incremental_flush_and_failure_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """离线替换连接边界，验证真实 SQL/Jsonb 参数、提交后游标与失败不丢 Span。"""
    batches: list[list[Any]] = []
    fail = False

    class Cursor:
        """最小异步游标，仅捕获生产代码真实执行的参数。"""

        async def __aenter__(self) -> "Cursor":
            """进入异步游标上下文。"""
            return self

        async def __aexit__(self, *args: Any) -> None:
            """退出游标。"""
            return None

        async def executemany(self, sql: str, rows: list[Any]) -> None:
            """检查批量 INSERT 的目标和完整参数。"""
            if fail:
                raise RuntimeError("table not initialized")
            assert "INSERT INTO session_trace_spans" in sql
            assert "created_at" in sql and len(rows[0]) == 9
            batches.append(rows)

    class Connection:
        """仅模拟连接资源生命周期。"""

        async def __aenter__(self) -> "Connection":
            """进入事务连接。"""
            return self

        async def __aexit__(self, *args: Any) -> None:
            """退出连接。"""
            return None

        async def execute(self, sql: str, values: tuple[Any, ...]) -> None:
            """会话终态与 Span 共享同一个 PG 事务。"""
            assert "INSERT INTO diagnostic_sessions" in sql and "ON CONFLICT (session_id)" in sql
            assert values[:3] == ("pg-offline", "FAULT_DIAGNOSIS", "COMPLETED")
            assert values[5:8] == (3, 4, 123) and values[-1].obj["final_answer"] == "result"
            sessions.append(values)

        def cursor(self) -> Cursor:
            """提供异步游标。"""
            return Cursor()

        @staticmethod
        async def connect(dsn: str, connect_timeout: int) -> "Connection":
            """捕获连接但不联网。"""
            assert dsn == "offline-dsn"
            return Connection()

    monkeypatch.setattr(trace_module, "AsyncConnection", Connection)
    sessions: list[tuple[Any, ...]] = []
    recorder = TraceRecorder("pg-offline", tmp_path)
    assert await recorder.flush_to_postgres("offline-dsn") == 0
    recorder.record_span(1, "WORKER_LLM", "one", duration_ms=1, detail={"evidence": "a"})
    session = dict(mode="FAULT_DIAGNOSIS", status="COMPLETED", prompt_tokens=3, completion_tokens=4,
                   final_answer="result", last_error="")
    assert await recorder.flush_to_postgres("offline-dsn", session=session, latency_ms=123) == 1
    assert len(sessions) == 1
    assert await recorder.flush_to_postgres("offline-dsn") == 0
    recorder.record_span(2, "HOOK_TOOL", "two", duration_ms=2)
    assert await recorder.flush_to_postgres("offline-dsn") == 1
    assert [rows[0][3] for rows in batches] == ["one", "two"]
    assert batches[0][0][7].obj == {"evidence": "a"}
    recorder.record_span(3, "HOOK_TOOL", "pending", duration_ms=0)
    fail = True
    with pytest.raises(RuntimeError):
        await recorder.flush_to_postgres("offline-dsn")
    assert recorder._flushed_count == 2
    assert recorder.spans[-1].is_error and recorder.spans[-1].action_name == "trace.postgres_flush"
    assert _read_jsonl(recorder.transcript_path)[-1]["detail"]["error"] == "table not initialized"


def _git(workspace: Path, *args: str) -> str:
    """在临时靶场执行真实 Git，不调用网络或修改项目主仓库。"""
    return subprocess.run(
        ["git", *args], cwd=workspace, capture_output=True, text=True,
        encoding="utf-8", check=True, timeout=15,
    ).stdout


async def test_real_tools_file_grep_git_and_direct_sandbox(tmp_path: Path) -> None:
    """三个工具都运行真实结构；直接调用 handler 也不能越界或读取凭据。"""
    _git(tmp_path, "init", "-b", "main")
    target = tmp_path / "events.log"
    target.write_text("INFO start\nERROR old\n", encoding="utf-8")
    _git(tmp_path, "add", "events.log")
    commit_args = ("-c", "user.name=M2 Offline", "-c", "user.email=m2@example.invalid",
                   "-c", "commit.gpgsign=false", "commit", "-m")
    _git(tmp_path, *commit_args, "first")
    target.write_text("INFO start\nERROR new evidence\n", encoding="utf-8")
    _git(tmp_path, "add", "events.log")
    _git(tmp_path, *commit_args, "second")
    schemas, handlers = build_mvp_tool_bundle(tmp_path)
    assert {schema["function"]["name"] for schema in schemas} == {"read_workspace_file", "grep_logs", "read_git_diff"}
    file = await handlers["read_workspace_file"]({"path": "events.log", "start_line": 2, "end_line": 2})
    assert file == "events.log:2: ERROR new evidence"
    grep = await handlers["grep_logs"]({"path": ".", "pattern": "ERROR"})
    assert "events.log:2: ERROR new evidence" in grep
    diff = await handlers["read_git_diff"]({"path": "events.log"})
    assert "-ERROR old" in diff and "+ERROR new evidence" in diff
    with pytest.raises(ValueError):
        await handlers["read_git_diff"]({"target": "--output=secret"})
    for args in ({"path": ".env"}, {"path": "../outside"}):
        with pytest.raises(PermissionError):
            await handlers["read_workspace_file"](args)
    with pytest.raises(FileNotFoundError):
        await handlers["read_workspace_file"]({"path": "missing.log"})


@pytest.mark.parametrize("scenario", ["normal", "security", "circuit", "max_turns", "prompt_too_long", "llm_error"])
async def test_graph_full_trace_all_terminal_paths(scenario: str, tmp_path: Path) -> None:
    """正常、安全、熔断、封顶和两类模型异常均留下完整、可配对、未压缩的轨迹。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.log").write_text("INFO\nERROR evidence\n", encoding="utf-8")
    (workspace / ".env").write_text("SECRET_MUST_NOT_LEAK", encoding="utf-8")
    large = "START\n" + "x" * 81920 + "\nERROR tail"
    (workspace / "large.log").write_text(large, encoding="utf-8")
    max_turns = 8
    if scenario == "normal":
        replies = [_reply(calls=[_call(args={"path": "evidence.log"})]), _reply("evidence.log:2: ERROR evidence")]
    elif scenario == "security":
        replies = [_reply(calls=[
            _call(args={"path": ".env"}, call_id="env"),
            _call(args={"path": "../outside"}, call_id="outside"),
        ]), _reply("安全拒绝")]
    elif scenario == "circuit":
        replies = [
            _reply(calls=[_call(args={"path": "missing.log"}, call_id=f"missing-{index}")])
            for index in range(3)
        ] + [_reply("CIRCUIT_OPEN 已停止重试")]
    elif scenario == "max_turns":
        max_turns = 2
        replies = [
            _reply(calls=[_call(args={"path": "evidence.log"}, call_id=f"cap-{index}")])
            for index in range(2)
        ]
    elif scenario == "prompt_too_long":
        replies = [_reply(calls=[_call(args={"path": "large.log"})]), PromptTooLongError("offline overflow")]
    else:
        replies = [ConnectionError("offline transport failure")]
    client = FakeClient(replies)
    graph = MvpDiagnosticGraph(client, workspace, transcripts_dir=tmp_path / "traces", max_turns=max_turns)
    result = await graph.arun("真实文件诊断", session_id=scenario)
    records = _read_jsonl(result.transcript_path)
    snapshot = [record for record in records if record["record_type"] == "transcript_snapshot"][-1]
    assert snapshot["messages"] == result.state["messages"]
    assert snapshot["status"] == result.status
    assert snapshot["meta"]["context_compacted"] is False
    assert result.state["messages"][0]["content"].startswith(DEFAULT_L1_IMMUTABLE_BOUNDARY)
    assert not {"COMPACT", "RAG", "GOAL_JUDGE"} & {span.stage for span in result.trace_spans}
    _assert_pairs(result.state["messages"])
    assert len(client.requests) <= max_turns
    if scenario == "normal":
        assert result.status == "COMPLETED" and result.state["prompt_tokens"] == 6
        assert result.state["completion_tokens"] == 10
    elif scenario == "security":
        assert "SECRET_MUST_NOT_LEAK" not in json.dumps(snapshot)
        assert sum(span.detail.get("code") == "SECURITY_BLOCKED" for span in result.trace_spans) == 2
    elif scenario == "circuit":
        assert result.circuit_open_count == 1
        assert sum(span.detail.get("code") == "EXEC_ERROR" for span in result.trace_spans) == 2
        assert any(span.detail.get("code") == "CIRCUIT_OPEN" for span in result.trace_spans)
    elif scenario == "max_turns":
        assert result.status == "MAX_TURNS" and len(client.requests) == 2
        last = ToolEnvelope.from_json(result.state["messages"][-1]["content"])
        assert last is not None and last.meta["executed"] is False
    elif scenario == "prompt_too_long":
        assert result.status == "ERROR" and snapshot["error"] == "PROMPT_TOO_LONG"
        assert "x" * 81920 in json.dumps(snapshot)
        assert any(span.is_error and span.stage == "WORKER_LLM" for span in result.trace_spans)
    else:
        assert result.status == "ERROR" and snapshot["error"] == "ConnectionError"


async def test_graph_real_grep_and_git_end_to_end(tmp_path: Path) -> None:
    """模型选择 grep 和 Git 工具时，真实图返回实际行号与修订差异再结单。"""
    _git(tmp_path, "init", "-b", "main")
    path = tmp_path / "events.log"
    path.write_text("ERROR before\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    commit = ("-c", "user.name=M2 Offline", "-c", "user.email=m2@example.invalid",
              "-c", "commit.gpgsign=false", "commit", "-m")
    _git(tmp_path, *commit, "first")
    path.write_text("ERROR after\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, *commit, "second")
    client = FakeClient([
        _reply(calls=[_call("grep_logs", {"path": "events.log", "pattern": "ERROR"}, "grep"),
                      _call("read_git_diff", {"path": "events.log"}, "diff")]),
        _reply("events.log:1 的错误已变更"),
    ])
    result = await MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / "traces").arun("核对日志差异")
    assert result.status == "COMPLETED"
    outputs = [ToolEnvelope.from_json(message["content"]) for message in client.requests[1] if message["role"] == "tool"]
    assert len(outputs) == 2 and all(envelope is not None and envelope.ok for envelope in outputs)
    assert "events.log:1: ERROR after" in outputs[0].data
    assert "-ERROR before" in outputs[1].data


async def test_graph_sessions_reset_circuit_and_messages(tmp_path: Path) -> None:
    """同一实例的后续会话没有旧消息或熔断残留。"""
    client = FakeClient([_reply("first"), _reply("second")])
    graph = MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / "traces")
    graph._breaker.record_outcome("read_workspace_file", {"path": "missing"}, is_error=True)
    await graph.arun("first user", session_id="first")
    await graph.arun("second user", session_id="second")
    assert len(client.requests[1]) == 2
    assert client.requests[1][-1]["content"] == "second user"
    assert graph._breaker._args_failures == {}


def test_offline_baseline_cli_writes_truthful_report(tmp_path: Path) -> None:
    """真实子进程跑六题，前三题通过，后三题保留预期弱点，不能伪报全题满分。"""
    report = tmp_path / "report.json"
    command = [
        sys.executable, str(ROOT / "eval/run_v01_baseline.py"), "--mode", "offline",
        "--output", str(report), "--runtime-dir", str(tmp_path / "runtime"),
    ]
    process = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["pipeline_ok"] and data["mode"] == "offline"
    assert data["metrics"]["cases"] == 6
    assert data["metrics"]["pass_rate"] == 0.5
    assert data["metrics"]["protocol_compliance_rate"] == 1
    assert data["metrics"]["token_source"] == "offline_character_estimate"
    assert data["metrics"]["circuit_open_count"] == 1
    assert data["results"][3]["max_request_context_chars"] > 80_000
    assert data["results"][3]["status"] == "ERROR"
    for row in data["results"]:
        assert Path(row["transcript_path"]).is_file()


def _commit_fixture(workspace: Path, label: str) -> None:
    """只提交 pytest 临时仓库中的靶场数据，避免依赖开发者 Git 身份。"""
    _git(workspace, "add", "-A")
    _git(workspace, "-c", "user.name=M2 Offline", "-c", "user.email=m2@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-m", label)


async def test_git_diff_subdirectory_scope(tmp_path: Path) -> None:
    """默认 diff 限定子工作区；父级普通文件及凭据均不能进入结果。"""
    _git(tmp_path, "init", "-b", "main")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for version in ("before", "after"):
        (tmp_path / "outside.txt").write_text(f"PARENT_ONLY_{version}", encoding="utf-8")
        (tmp_path / ".env").write_text(f"PARENT_SECRET_{version}", encoding="utf-8")
        (workspace / "证据 空格.log").write_text(f"LOCAL_EVIDENCE_{version}", encoding="utf-8")
        (workspace / ".env.example").write_text(f"PUBLIC_TEMPLATE_{version}", encoding="utf-8")
        _commit_fixture(tmp_path, version)
    _, handlers = build_mvp_tool_bundle(workspace)
    for args in ({}, {"path": "证据 空格.log"}):
        output = await handlers["read_git_diff"](args)
        assert "LOCAL_EVIDENCE_after" in output
        assert "PARENT_ONLY" not in output and "PARENT_SECRET" not in output
    with pytest.raises(PermissionError):
        await handlers["read_git_diff"]({"path": "../outside.txt"})


@pytest.mark.parametrize(("filename", "change"), [
    (".env", "modify"), (".env.local", "modify"),
    ("server.key", "modify"), ("server.pem", "modify"), ("server.p12", "modify"),
    ("nested/.env", "modify"), (".env", "delete"), (".env", "rename"),
])
async def test_git_diff_sensitive_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, change: str,
) -> None:
    """真实 Git 预检拒绝敏感文件及其删除/重命名；拒绝前不得请求差异正文。"""
    _git(tmp_path, "init", "-b", "main")
    workspace = tmp_path / "workspace"
    secret = workspace / filename
    secret.parent.mkdir(parents=True)
    secret.write_text("FIXTURE_SECRET_before", encoding="utf-8")
    _commit_fixture(tmp_path, "before")
    if change == "delete":
        secret.unlink()
    elif change == "rename":
        secret.rename(workspace / "ordinary.txt")
    else:
        secret.write_text("FIXTURE_SECRET_after", encoding="utf-8")
    _commit_fixture(tmp_path, "after")
    commands: list[list[str]] = []
    real_run = subprocess.run

    def observe(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """仅观察参数，仍执行真实 Git；确认被拒绝后没有读取 patch 正文。"""
        commands.append(command)
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", observe)
    _, handlers = build_mvp_tool_bundle(workspace)
    for args in ({}, {"path": "."}):
        with pytest.raises(PermissionError, match="敏感凭据"):
            await handlers["read_git_diff"](args)
    assert len(commands) == 2
    assert all("--name-only" in command and "-z" in command for command in commands)
    assert all(command[-2:] == ["--", "."] for command in commands)


async def test_graph_second_tool_cancel_preserves_first_result(tmp_path: Path) -> None:
    """同批第二工具取消时，第一工具真实结果已写入消息快照与独立 Span。"""
    (tmp_path / "evidence.log").write_text("COMPLETE_FIRST_RESULT", encoding="utf-8")
    trace_path = tmp_path / "traces" / "batch-cancel.jsonl"
    client = FakeClient([_reply(calls=[
        _call(args={"path": "evidence.log"}, call_id="first"),
        _call("cancel_probe", {}, "second"),
    ])])
    graph = MvpDiagnosticGraph(client, tmp_path, transcripts_dir=trace_path.parent)
    second_started = False

    async def cancel_probe(args: dict[str, Any]) -> str:
        """第二工具开始时即检查第一工具已落盘，再注入取消信号。"""
        nonlocal second_started
        second_started = True
        spans = [record for record in _read_jsonl(trace_path) if record.get("stage") == "HOOK_TOOL"]
        assert len(spans) == 1
        assert spans[0]["detail"]["tool_message"]["tool_call_id"] == "first"
        raise asyncio.CancelledError("offline second tool cancellation")

    graph._tool_handlers["cancel_probe"] = cancel_probe
    try:
        result = await graph.arun("核查两个工具", session_id="batch-cancel")
    except asyncio.CancelledError:
        pass  # 不同 LangGraph 版本可能直接透传取消，也可能转换为节点错误。
    else:
        assert result.status == "ERROR"
    assert second_started
    records = _read_jsonl(trace_path)
    snapshot = [record for record in records if record["record_type"] == "transcript_snapshot"][-1]
    completed = [message for message in snapshot["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in completed] == ["first"]
    envelope = ToolEnvelope.from_json(completed[0]["content"])
    assert envelope is not None and envelope.ok
    assert envelope.data == "evidence.log:1: COMPLETE_FIRST_RESULT"
    spans = [record for record in records if record.get("stage") == "HOOK_TOOL"]
    assert len(spans) == 1 and spans[0]["detail"]["tool_message"] == completed[0]
    assert snapshot["status"] == "ERROR"


@pytest.mark.parametrize(("scenario", "reason"), [
    ("valid", ""), ("orphan", "孤儿"), ("duplicate", "重复"),
    ("wrong_order", "错序"), ("missing", "缺失"), ("no_results", "缺失"),
    ("interleaved", "缺失"), ("duplicate_call", "重复"),
])
def test_score_result_checks_tool_pairing(scenario: str, reason: str, tmp_path: Path) -> None:
    """有合法信封仍需顺序一一配对；缺失结果也必须使协议统计低于百分之百。"""
    score_result = runpy.run_path(str(ROOT / "eval/run_v01_baseline.py"))["score_result"]
    assistant = _reply(calls=[_call(call_id="a"), _call(call_id="b")])["assistant"]
    first = {"role": "tool", "tool_call_id": "a", "content": ToolEnvelope.success("evidence").to_json()}
    second = {**first, "tool_call_id": "b"}
    messages: list[dict[str, Any]] = [assistant, first, second]
    if scenario == "orphan":
        second["tool_call_id"] = "unknown"
    elif scenario == "duplicate":
        messages.append(deepcopy(first))
    elif scenario == "wrong_order":
        messages = [assistant, second, first]
    elif scenario == "missing":
        messages.pop()
    elif scenario == "no_results":
        messages = [assistant]
    elif scenario == "interleaved":
        messages.insert(2, {"role": "user", "content": "interrupt"})
    elif scenario == "duplicate_call":
        assistant["tool_calls"][1]["id"] = "a"
        second["tool_call_id"] = "a"
    state: CodeSentinelState = {
        "session_id": "pairing", "mode": "FAULT_DIAGNOSIS", "messages": messages,
        "turn_index": 1, "max_turns": 8, "prompt_tokens": 0, "completion_tokens": 0,
        "status": "COMPLETED", "final_answer": "evidence", "last_error": "",
    }
    result = MvpRunResult(state, [], tmp_path / "unused.jsonl", 0, 0.0)
    case = {
        "case_id": "pairing", "category": "protocol", "expected_behavior": "完整配对",
        "required_evidence_keywords": [], "expect_security_block": False, "expect_circuit_open": False,
    }
    row = score_result(case, result)
    assert row["protocol_messages"] >= 2
    if scenario == "valid":
        assert row["passed"] and row["valid_protocol_messages"] == row["protocol_messages"]
    else:
        assert not row["passed"] and reason in row["bad_case_summary"]
        assert row["valid_protocol_messages"] < row["protocol_messages"]
