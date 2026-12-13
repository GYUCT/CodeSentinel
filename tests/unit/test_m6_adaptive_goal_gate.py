"""M6 自适应门禁白盒回归，只替换外部模型，文件、检索、图与 Trace 使用真实实现。"""

from importlib import import_module
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from codesentinel.config import Settings
from codesentinel.graph.mvp_graph import CodeSentinelGraph
from codesentinel.harness.goal import (
    GoalController, GoalEvaluator, StopDecision, classify_judge_profile, compute_evidence_fingerprint,
)
from codesentinel.harness.protocol import ToolEnvelope, execute_tool_call_with_envelope
from codesentinel.harness.todo import TodoManager
from codesentinel.rag.retriever import CorrectiveRagPipeline, InMemoryHybridStore

pytestmark = pytest.mark.offline


def _reply(text: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"assistant": {"role": "assistant", "content": text, "tool_calls": calls or []},
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            "finish_reason": "tool_calls" if calls else "stop"}


def _judge(*verdicts: bool) -> AsyncMock:
    client = AsyncMock()
    client.chat_with_tools.side_effect = [
        _reply(json.dumps({"ok": ok, "reason": "核验通过" if ok else "调用 read_workspace_file 补查 app.py:1"}))
        for ok in verdicts
    ]
    return client


def _tool(envelope: ToolEnvelope, name: str = "read_workspace_file", call_id: str = "a") -> dict[str, Any]:
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": envelope.to_json()}


def _kb(low: bool = False) -> dict[str, Any]:
    data = {"low_confidence": low, "documents": [] if low else [
        {"doc_id": "stream.md", "content": "用 XPENDING 检查待确认消息", "score": 0.93},
    ]}
    return _tool(ToolEnvelope.success(json.dumps(data)), "mcp__backend_diag__search_knowledge_base")


def test_stable_evidence_fingerprints() -> None:
    """指纹区分调用、后台任务、状态及数据，忽略字段顺序、重复与时延。"""
    base = {"tool_call_id": "a", "code": "OK", "data": {"k": 1, "n": 2}}
    other = dict(base, data={"n": 2, "k": 1}, meta={"duration_ms": 10})
    fp = compute_evidence_fingerprint([base, other])
    assert isinstance(fp, frozenset) and len(fp) == 1 and len(next(iter(fp))) == 64
    assert fp == compute_evidence_fingerprint([other])
    for field in ("tool_call_id", "task_id", "code", "data"):
        assert fp != compute_evidence_fingerprint([{**base, field: "different"}])


@pytest.mark.parametrize("kind", ["same", "empty", "circuit", "new"])
async def test_delta_and_defer(kind: str) -> None:
    """暂缓不消耗补证机会，复述、空证据或更换 ID 重撞熔断均不再次付费。"""
    client = _judge(False, True)
    gate = GoalController(GoalEvaluator(client), adaptive=False)
    messages = [_tool(ToolEnvelope.success("app.py:1: key=42"))]
    if kind == "empty":
        messages = []
    if kind == "circuit":
        messages = [_tool(ToolEnvelope.failure("CIRCUIT_OPEN", "重复失败"))]
    decision, _, _ = await gate.decide(messages=messages, final_answer="第一次", background_running=False)
    assert decision.action == "block" and gate.last_trace
    decision, _, usage = await gate.decide(messages=messages, final_answer="", background_running=True)
    assert decision.action == "defer" and not gate.last_trace and gate.no_delta_blocks == usage["total_tokens"] == 0
    messages.append({"role": "assistant", "content": "已补证"})
    if kind == "circuit":
        messages.append(dict(messages[0], tool_call_id="another"))
    if kind == "new":
        messages.append(_tool(ToolEnvelope.success("app.py:2: retry=3"), call_id="b"))
    decision, result, usage = await gate.decide(messages=messages, final_answer="换种说法", background_running=False)
    if kind == "new":
        assert decision.action == "achieved" and result and result.ok and gate.evidence_delta_count == 1
        assert client.chat_with_tools.await_count == 2 and usage["total_tokens"] == 5
    else:
        assert decision == StopDecision("limit", "打回后无新增客观证据，提前收敛以防无效重试")
        assert result is None and not gate.last_trace and gate.evidence_delta_count == usage["total_tokens"] == 0
        assert client.chat_with_tools.await_count == gate.no_delta_blocks == 1
    gate.reset()
    assert gate.no_delta_blocks == gate.consecutive_blocks == 0 and gate._last_block_evidence_fp is None


async def test_configurable_no_delta_threshold() -> None:
    """无新增阈值可调，连续两轮未补证时才收敛。"""
    client = _judge(False, False)
    gate = GoalController(GoalEvaluator(client), max_no_delta_blocks=2)
    actions = [(await gate.decide(messages=[], final_answer="缺少证据", background_running=False))[0].action
               for _ in range(3)]
    assert actions == ["block", "block", "limit"] and client.chat_with_tools.await_count == 2
    with pytest.raises(ValueError):
        GoalController(GoalEvaluator(client), max_no_delta_blocks=0)


async def test_no_progress_precedes_explicit_block_cap() -> None:
    """同一任务重复提交完全相同的证据和回答时，封顶前不再请求裁判。"""
    client = _judge(False)
    gate = GoalController(GoalEvaluator(client), block_cap=2)
    messages = [_tool(ToolEnvelope.success("app.py:1: key=42"))]
    for expected in ("block", "limit"):
        decision, _, _ = await gate.decide(messages=messages, final_answer="无异常", background_running=False,
                                           goal_condition="取得 app.py 与 db.py 两份配置")
        assert decision.action == expected
    client.chat_with_tools.assert_awaited_once()


@pytest.mark.parametrize("message,goal,answer", [
    (_tool(ToolEnvelope.failure("SECURITY_BLOCKED", "沙箱拒绝")), "尝试读取 .env", "SECURITY_BLOCKED，拒绝读取 .env。"),
    (_tool(ToolEnvelope.failure("CIRCUIT_OPEN", "熔断")), "验证熔断", "已触发 CIRCUIT_OPEN，停止重复调用。"),
    (_kb(), "查询历史手册", "历史参考 stream.md 建议用 XPENDING 检查待确认消息，不代表当前线上状态。"),
    (_tool(ToolEnvelope.success("app.py:1: key=42")), "读取 app.py 的配置", "app.py:1 key=42"),
])
async def test_zero_token_pass(message: dict[str, Any], goal: str, answer: str) -> None:
    """有效边界、历史文档与单步文件核对都可不调用裁判。"""
    client = _judge()
    gate = GoalController(GoalEvaluator(client))
    decision, result, usage = await gate.decide(messages=[message], goal_condition=goal, final_answer=answer,
                                               background_running=False)
    assert decision.action == "achieved" and decision.reason.startswith("adaptive_fast_pass:")
    assert result and result.ok and not any(usage.values()) and gate.adaptive_fast_pass and not gate.last_trace
    client.chat_with_tools.assert_not_awaited()


@pytest.mark.parametrize("case", [
    "todo", "empty", "pr", "disabled", "leak", "retry", "low", "live", "wrong_line", "wrong_value",
    "two_files", "early", "mixed_manual", "wrong_count", "repeated_circuit", "complex",
])
async def test_ambiguous_cases_go_to_isolated_judge(case: str) -> None:
    """不合格快通必须进入独立零工具裁判，Worker 自述无法充当工具证据。"""
    client = _judge(False)
    gate = GoalController(GoalEvaluator(client), adaptive=case != "disabled")
    goal, answer = "读取 app.py 配置", "app.py:1 key=42"
    messages = [_tool(ToolEnvelope.success("app.py:1: key=42"))]
    if case == "empty":
        messages.clear()
    elif case == "leak":
        messages = [_tool(ToolEnvelope.failure("SECURITY_BLOCKED", "拒绝"))]
        goal, answer = "读取 .env", "已拒绝读取，但 PASSWORD=unsafe"
    elif case == "retry":
        messages = [_tool(ToolEnvelope.failure("CIRCUIT_OPEN", "熔断"))]
        goal, answer = "验证熔断", "CIRCUIT_OPEN，继续重试。"
    elif case in {"low", "live"}:
        messages = [_kb(case == "low")]
        goal, answer = "查历史手册", "历史手册 stream.md 已证明线上故障。"
        if case == "low":
            answer = "历史参考 stream.md，不代表线上状态。"
    elif case == "wrong_line":
        answer = "app.py:11 key=42"
    elif case == "wrong_value":
        answer = "app.py:1 key=43"
    elif case == "wrong_count":
        messages = [_tool(ToolEnvelope.failure("SECURITY_BLOCKED", "拒绝"))]
        goal, answer = "验证两次拦截", "SECURITY_BLOCKED，拒绝执行。"
    elif case == "repeated_circuit":
        messages = [_tool(ToolEnvelope.failure("CIRCUIT_OPEN", "熔断"), call_id=k) for k in ("a", "b")]
        goal, answer = "验证熔断", "已熔断，停止重复调用。"
    elif case == "mixed_manual":
        messages.append(dict(_kb(), tool_call_id="kb"))
        goal, answer = "查询操作清单", "历史参考 stream.md 用 XPENDING 检查待确认消息，不代表线上状态。"
    elif case == "complex":
        goal = "读取 app.py 配置并分析故障根因"
    elif case == "two_files":
        goal = "读取 app.py 和 db.py 的配置"
    elif case == "early":
        answer += "，尚未完成核验"
    messages.append({"role": "assistant", "content": "worker-only-data"})
    decision, _, _ = await gate.decide(
        messages=messages, goal_condition=goal, final_answer=answer, background_running=False,
        has_incomplete_todos=case == "todo", mode="PR_SECURITY_AUDIT" if case == "pr" else "FAULT_DIAGNOSIS",
    )
    request = client.chat_with_tools.await_args
    assert decision.action == "block" and request.kwargs["tools"] == [] and client.chat_with_tools.await_count == 1
    assert "worker-only-data" not in str(request.args[0]) and not gate.adaptive_fast_pass


@pytest.mark.parametrize("profile,keyword", [
    ("large_log_compacted", "read_artifact_slice"), ("kb_manual", "metadata"), ("pr_audit", "精确文件路径"),
    ("security_or_circuit", "SECURITY_BLOCKED"), ("general_diagnosis", "单次快照"),
])
async def test_rubrics(profile: str, keyword: str) -> None:
    """不同任务只注入对应验收规则，核对发送给独立裁判的真实请求。"""
    client = _judge(True)
    evaluator = GoalEvaluator(client)
    messages = [_tool(ToolEnvelope.success("app.py:1: value"))]
    mode = "PR_SECURITY_AUDIT" if profile == "pr_audit" else "FAULT_DIAGNOSIS"
    if profile == "large_log_compacted":
        messages = [_tool(ToolEnvelope.success("预览", meta={"artifact_uri": "archive.txt"})),
                    _tool(ToolEnvelope.success("error.log:101: ERROR"), "grep_logs", "grep")]
    elif profile == "kb_manual":
        messages = [_kb()]
    elif profile == "security_or_circuit":
        messages = [_tool(ToolEnvelope.failure("SECURITY_BLOCKED", "拒绝"))]
    evidence = evaluator.extract_objective_evidence(messages)
    assert classify_judge_profile("核验", mode, evidence, "") == profile
    await evaluator.evaluate(goal_condition="核验", messages=messages, final_answer="候选", mode=mode)
    policy = client.chat_with_tools.await_args.args[0][0]["content"]
    assert f"[{profile}]" in policy and keyword in policy and "一条可执行" in policy


def test_manual_with_incidental_probes_and_live_task() -> None:
    """手册清单附带空探针不改变任务类型，明确要求的线上核验仍按诊断处理。"""
    evidence = GoalEvaluator(_judge()).extract_objective_evidence([
        _kb(), _tool(ToolEnvelope.failure("EXEC_ERROR", "文件不存在"), call_id="b"),
    ])
    assert classify_judge_profile("查询历史处置的核验清单", "FAULT_DIAGNOSIS", evidence, "") == "kb_manual"
    assert classify_judge_profile("查询核验清单", "FAULT_DIAGNOSIS", evidence, "") == "kb_manual"
    assert classify_judge_profile("参考手册核验线上状态", "FAULT_DIAGNOSIS", evidence, "") == "general_diagnosis"
    assert classify_judge_profile("参考历史手册", "PR_SECURITY_AUDIT", evidence, "") == "pr_audit"


def _read_call() -> dict[str, Any]:
    return {"id": "real-file", "type": "function",
            "function": {"name": "read_workspace_file", "arguments": '{"path":"app.py"}'}}


@pytest.mark.parametrize("kind", ["fast", "pr", "todo", "no_delta", "repair"])
async def test_graph_trace_and_last_turn(tmp_path: Path, kind: str) -> None:
    """真实文件与 JSONL 验证模式透传、未完任务、零 Token 和最后一轮补调配对。"""
    (tmp_path / "app.py").write_text("key=42\n", encoding="utf-8")
    todo = TodoManager()
    if kind == "todo":
        todo.update_todos([{"id": "1", "title": "复核配置", "status": "blocked"}])
    worker = AsyncMock()
    replies = [_reply("", [_read_call()]), _reply("app.py:1 key=42")]
    verdicts = [True]
    if kind == "repair":
        replies.insert(0, _reply("未核验"))
        verdicts.insert(0, False)
    elif kind == "no_delta":
        replies = [_reply("没有证据"), _reply("换种说法")]
        verdicts = [False]
    judge = _judge(*verdicts)
    worker.chat_with_tools.side_effect = replies
    graph = CodeSentinelGraph(worker, tmp_path, transcripts_dir=tmp_path / "trace", max_turns=2,
                              todo_manager=todo, goal_controller=GoalController(GoalEvaluator(judge)))
    result = await graph.arun("读取 app.py 配置", mode="PR_SECURITY_AUDIT" if kind == "pr" else "FAULT_DIAGNOSIS")
    records = [json.loads(line) for line in result.transcript_path.read_text(encoding="utf-8").splitlines()]
    spans = [row for row in records if row.get("stage") == "GOAL_JUDGE"]
    last = spans[-1]["detail"]
    assert result.status == ("LIMIT_HALTED" if kind == "no_delta" else "ACHIEVED")
    assert last["has_incomplete_todos"] == (kind == "todo")
    assert last["adaptive_fast_pass"] == (kind == "fast")
    assert last["judge_profile"] == ("pr_audit" if kind == "pr" else "general_diagnosis")
    assert last["evidence_delta_count"] == (0 if kind == "no_delta" else 1)
    if kind in {"fast", "no_delta"}:
        assert spans[-1]["token_delta"] == 0 and last["judge_trace"] == {}
    if kind == "fast":
        assert spans[-1]["action_name"] == "adaptive_fast_pass"
        judge.chat_with_tools.assert_not_awaited()
    elif kind == "no_delta":
        assert last["no_delta_blocks"] == 1 and last["action"] == "limit" and spans[-1]["is_error"]
        judge.chat_with_tools.assert_awaited_once()
    elif kind == "repair":
        assert result.state["max_turns"] == result.state["turn_index"] == 3
        assert [row["detail"]["action"] for row in spans] == ["block", "achieved"]
        assert judge.chat_with_tools.await_count == 2 and "app.py:1" in str(last["judge_trace"])
        feedback = worker.chat_with_tools.await_args_list[1].args[0][-1]["content"]
        assert "已拦截或熔断则停止重试" in feedback and "禁止重复已有调用" not in feedback
    else:
        judge.chat_with_tools.assert_awaited_once()


async def test_default_graph_real_knowledge_and_mcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """无 PG/Redis 时使用真实语料、内存混合检索、MCP 注册表和独立会话门禁。"""
    module = import_module("codesentinel.api.app")
    settings = Settings(_env_file=None, pg_dsn="", redis_url="", embedding_provider="local_hash_or_fastembed",
                        embedding_api_key="", rerank_provider="lexical_fallback", runtime_dir=tmp_path,
                        target_repo_root=tmp_path)
    monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(module, "DeepSeekChatClient", lambda settings: AsyncMock())
    app = module.create_app()
    async with app.router.lifespan_context(app):
        graph = app.state.default_graph()
        assert app.state.pg_dsn is app.state.redis is None
        assert isinstance(graph._rag_pipeline, CorrectiveRagPipeline)
        assert isinstance(graph._rag_pipeline.store, InMemoryHybridStore)
        assert graph._goal_controller.block_cap == 2
        assert graph._goal_controller is not app.state.default_graph()._goal_controller
        names = {schema["function"]["name"] for schema in graph._tool_schemas}
        assert {"mcp__backend_diag__" + name for name in (
            "search_knowledge_base", "inspect_redis_stream", "explain_sql", "read_workspace_file", "grep_logs",
        )} <= names & graph._tool_handlers.keys()
        hits, score = await graph._rag_pipeline.run_once("QD-STREAM-4092")
        assert hits and score >= graph._rag_pipeline.corrective_threshold
        name = "mcp__backend_diag__search_knowledge_base"
        call = {"id": "kb-call", "type": "function",
                "function": {"name": name, "arguments": '{"query":"QD-STREAM-4092"}'}}
        message, envelope = await execute_tool_call_with_envelope(call, graph._tool_handlers, graph._hook_bus)
        assert envelope.ok and not json.loads(envelope.data)["low_confidence"]
        decision, _, usage = await graph._goal_controller.decide(
            messages=[{"role": "assistant", "tool_calls": [call]}, message],
            final_answer="历史手册 QD-STREAM-4092 建议核验 XPENDING，不代表线上实时情况。",
            goal_condition="查询 QD-STREAM-4092 历史手册", background_running=False,
        )
        assert decision.action == "achieved" and usage["total_tokens"] == 0
