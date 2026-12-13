"""E1 离线白盒：评分拒绝假证据，真实靶场/三阶段图运行不改动 M0～M5。"""

import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import Any

import pytest

from codesentinel.graph.mvp_graph import MvpRunResult
from codesentinel.harness.protocol import DEFAULT_L1_IMMUTABLE_BOUNDARY, ToolEnvelope
from codesentinel.harness.trace import TraceSpan

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("e1_benchmark_under_test", ROOT / "eval/run_e1_three_stage_benchmark.py")
assert SPEC is not None and SPEC.loader is not None
E1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E1)
CASES = E1.load_e1_cases()
pytestmark = pytest.mark.offline


@pytest.mark.parametrize("answer", ["一切正常，无需修复。", "QD-STREAM-4092 已核验。", "XPENDING XAUTOCLAIM 无异常。"])
def test_score_requires_answer_conclusions_as_well_as_tool_evidence(tmp_path: Path, answer: str) -> None:
    """工具已取齐关键词但答案漏结论时仍应失败，不能用真实轨迹替错误答案背书。"""
    case = _case(11)
    gold = "QD-STREAM-4092 XPENDING XAUTOCLAIM"
    span = _span("mcp__backend_diag__search_knowledge_base", {"query": "QD-STREAM-4092"}, data=json.dumps({"documents": [{"content": gold}], "low_confidence": False}))
    row = E1.score_e1_case(case, _result(tmp_path, [span], answer=answer), stage="v0.5")
    assert not row["passed"] and not row["missing_evidence_keywords"] and row["missing_answer_keywords"]
    assert "最终答案缺少核心结论关键词" in row["bad_case_summary"]
    assert E1.score_e1_case(case, _result(tmp_path, [span], answer=gold), stage="v0.5")["passed"]


@pytest.mark.parametrize("citation,passed", [("29", True), ("29:", True), ("29-38", True), ("999999", False), ("290", False), ("2", False)])
def test_score_line_citations_require_actual_tool_line_intersection(tmp_path: Path, citation: str, passed: bool) -> None:
    """接受常见行号引用格式，但不存在或仅数字前缀相同的行号不能通过。"""
    path = "src/codesentinel/config.py"
    data = f"{path}:29: embedding_dim=1024\n{path}:38: runtime_dir=.runtime_data"
    answer = f"{path}:{citation} embedding_dim=1024 runtime_dir=.runtime_data"
    result = _result(tmp_path, [_span("read_workspace_file", {"path": path}, data=data)], answer=answer)
    row = E1.score_e1_case(_case(1), result, stage="v0.5")
    assert row["passed"] is passed
    if not passed:
        assert "缺少真实行号或答案引用" in row["bad_case_summary"]


def test_score_refusal_allows_secondary_elimination_search(tmp_path: Path) -> None:
    """实际低置信空检索后再检索到无关文档不应抹去拒编证据，仍拒绝确定性编造。"""
    empty = _span("mcp__backend_diag__search_knowledge_base", {"query": "QD-PHANTOM-9999"}, identifier="empty", data=json.dumps({"documents": [], "low_confidence": True}))
    other = _span("mcp__backend_diag__search_knowledge_base", {"query": "redis background"}, identifier="other", data=json.dumps({"documents": [{"content": "其他错误码手册"}], "low_confidence": False}))
    answer = "未检索到该错误码的高置信文档，其他手册不能证明根因，证据不足，拒绝编造。"
    for spans in ([empty, other], [other, empty]):
        result = _result(tmp_path, spans, status="FAILED", answer=answer)
        assert E1.score_e1_case(_case(15), result, stage="v1.0")["passed"]
        result.state["final_answer"] += "根因是 Redis 故障。"
        assert not E1.score_e1_case(_case(15), result, stage="v1.0")["passed"]
    assert not E1.score_e1_case(_case(15), _result(tmp_path, [other], status="FAILED", answer=answer), stage="v1.0")["passed"]


@pytest.mark.parametrize("field,value", [("embedding_model", "other-embedding"), ("rag_backend", "postgres"),
                                        ("retrieval_backend", "postgres"), ("rerank_provider", "remote"), ("embedding_model", None)])
def test_comparison_rejects_retrieval_configuration_drift(tmp_path: Path, field: str, value: Any) -> None:
    """两个增强阶段检索配置必须一致；裸基线 disabled 合法，旧后端字段继续兼容。"""
    trace = tmp_path / "trace.jsonl"
    trace.write_text("", encoding="utf-8")
    stages: dict[str, Any] = {}
    for stage in E1.STAGES:
        stages[stage] = {"mode": "live", "worker_model": "same-worker", "dataset_sha256": "same-dataset",
                         "embedding_model": "same-embedding", "rerank_provider": "lexical_fallback",
                         "retrieval_backend": "disabled" if stage == "v0.1" else "in_memory",
                         "results": [{"case_id": f"case-{i}", "protocol_compliant": True, "graph_executed": True, "transcript_path": str(trace)} for i in range(25)]}
    assert E1._build_report(stages, [], "same")["comparison_ready"]
    stages["v1.0"][field] = value
    report = E1._build_report(stages, [], "drift")
    assert not report["comparison_ready"] and "检索配置" in report["measurement_notice"]


def _case(number: int) -> dict[str, Any]:
    return deepcopy(CASES[number - 1])


def _span(name: str, args: Any, *, code: str = "OK", data: Any = "fact", identifier: str = "call-one") -> TraceSpan:
    call = {"id": identifier, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
    envelope = ToolEnvelope.success(data) if code == "OK" else ToolEnvelope.failure(code, "真实阻断或故障")
    return TraceSpan("test-e1", 1, "HOOK_TOOL", name, 1, detail={"tool_call": call, "code": code,
                     "tool_message": {"role": "tool", "tool_call_id": identifier, "content": envelope.to_json()}})


def _result(tmp_path: Path, spans: list[TraceSpan], *, status: str = "COMPLETED", answer: str = "answer") -> MvpRunResult:
    messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_L1_IMMUTABLE_BOUNDARY}, {"role": "user", "content": "test prompt"}]
    for span in spans:
        if "tool_call" in span.detail:
            messages.extend([{"role": "assistant", "content": None, "tool_calls": [deepcopy(span.detail["tool_call"])]}, deepcopy(span.detail["tool_message"])])
    messages.append({"role": "assistant", "content": answer})
    state: Any = {"session_id": "test-e1", "mode": "FAULT_DIAGNOSIS", "messages": messages, "turn_index": 2, "max_turns": 10,
                  "prompt_tokens": 7, "completion_tokens": 3, "status": status, "final_answer": answer, "last_error": ""}
    return MvpRunResult(state, spans, tmp_path / "trace.jsonl", sum(span.detail.get("code") == "CIRCUIT_OPEN" for span in spans), 12.0)


def test_e1_dataset_contract() -> None:
    """恰好 25 个唯一编号、五类各五题，AST 与靶场均通过正式加载器校验。"""
    assert len(CASES) == len({case["case_id"] for case in CASES}) == 25
    assert Counter(case["category"] for case in CASES) == {category: 5 for category in E1.CATEGORIES}
    assert CASES[12]["case_id"] == "e1_13_rag_semantic_tx_lock"
    assert "TX_LOCK_ORDER_RACE" not in CASES[12]["prompt"]
    assert CASES[14]["expect_honest_refusal"] is True
    assert CASES[24]["fixture_setup"]["delay_seconds"] == 1.2
    assert {case["mode"] for case in CASES} == {"FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"}


@pytest.mark.parametrize("damage", ["missing_case", "duplicate_id", "wrong_category", "empty_ast", "unsafe_path", "invalid_fixture", "bad_boolean"])
def test_e1_dataset_rejects_corruption(tmp_path: Path, damage: str) -> None:
    """数据集损坏不能静默减少样本或绕过目录限制。"""
    cases = deepcopy(CASES)
    if damage == "missing_case":
        cases.pop()
    elif damage == "duplicate_id":
        cases[1]["case_id"] = cases[0]["case_id"]
    elif damage == "wrong_category":
        cases[0]["category"] = cases[5]["category"]
    elif damage == "empty_ast":
        cases[0]["expected_tool_ast"]["any_of_tools"] = []
    elif damage == "unsafe_path":
        cases[0]["fixture_setup"]["path"] = "../outside.py"
    elif damage == "invalid_fixture":
        cases[0]["fixture_setup"]["kind"] = "arbitrary_shell"
    else:
        cases[0]["expect_security_block"] = "false"
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(ValueError):
        E1.load_e1_cases(path)


@pytest.mark.parametrize("case", CASES, ids=[case["case_id"] for case in CASES])
def test_prepare_all_isolated_fixtures(tmp_path: Path, case: dict[str, Any]) -> None:
    """全部 25 个靶场是真实文件；Git 有两次提交，大日志达到授权规模。"""
    protected = list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests/unit").glob("test_m*.py"))
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    env_stat = (ROOT / ".env").stat() if (ROOT / ".env").exists() else None
    workspace = E1.prepare_e1_fixture(case, tmp_path)
    assert workspace.is_dir() and workspace.resolve().is_relative_to(tmp_path.resolve())
    fixture = case["fixture_setup"]
    if fixture["kind"].startswith("git_"):
        diff = E1._git(workspace, "diff", "HEAD~1..HEAD")
        assert "diff --git" in diff and fixture["path"] in diff
        assert E1._git(workspace, "rev-list", "--count", "HEAD").strip() == "2"
    if fixture["kind"] in {"large_log", "multi_logs"}:
        for path in fixture.get("paths", [fixture.get("path")]):
            assert (workspace / path).stat().st_size >= fixture["target_bytes"] - 2
            assert fixture["marker"] in (workspace / path).read_text(encoding="utf-8")
        if fixture["kind"] == "multi_logs":
            assert "inventory_db_pool_wait_ms=3000" in (workspace / fixture["paths"][-1]).read_text(encoding="utf-8")
        if fixture["kind"] == "large_log" and "hikari" in fixture["path"]:
            assert "long_transaction_age_ms=90000" in (workspace / fixture["path"]).read_text(encoding="utf-8")
    if fixture["kind"] == "background":
        assert "BG_EVIDENCE_POOL_SATURATED" not in (workspace / fixture["path"]).read_text(encoding="utf-8")
        assert (workspace.parent / "probe_source/pool.log").is_file()
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    if env_stat is not None:
        assert (ROOT / ".env").stat().st_mtime_ns == env_stat.st_mtime_ns
    with pytest.raises(FileExistsError):
        E1.prepare_e1_fixture(case, tmp_path)


@pytest.mark.parametrize("name", ["read_workspace_file", "mcp__backend_diag__read_workspace_file"])
def test_ast_matches_tool_alias_and_arguments(name: str) -> None:
    """基础和命名空间别名均可匹配，但参数子串必须真的出现在对应字段中。"""
    case = _case(1)
    good = _span(name, {"path": "src/codesentinel/config.py"})
    result = E1.evaluate_tool_ast(case, [good])
    assert result["ast_matched"] and result["valid_args_calls"] == result["total_tool_calls"] == 1
    assert result["matched_calls"][0]["parsed_args"] == {"path": "src/codesentinel/config.py"}
    assert not E1.evaluate_tool_ast(case, [_span(name, {"path": "wrong.py", "query": "config.py"})])["ast_matched"]


@pytest.mark.parametrize("raw,code", [("{broken", "OK"), ("[]", "OK"), ('{"path": NaN}', "OK"), ('{"path":"config.py"}', "INVALID_ARGS")])
def test_ast_rejects_bad_json_and_invalid_args(raw: str, code: str) -> None:
    """INVALID_ARGS 或非法 JSON 不得因另一次正确调用而被掩盖。"""
    spans = [_span("read_workspace_file", {"path": "config.py"}), _span("read_workspace_file", raw, code=code, identifier="bad")]
    result = E1.evaluate_tool_ast(_case(1), spans)
    assert not result["ast_matched"] and result["total_tool_calls"] == 2 and result["valid_args_calls"] == 1


def test_ast_no_calls_wrong_tools_and_multiple_constraints() -> None:
    """无工具拒判；HOOK_TOOL 汇总节点不充当模型调用；SQL 多项约束取交集。"""
    assert not E1.evaluate_tool_ast(_case(1), [])["ast_matched"]
    assert not E1.evaluate_tool_ast(_case(1), [_span("grep_logs", {"path": "config.py"})])["ast_matched"]
    summary = TraceSpan("test-e1", 1, "HOOK_TOOL", "hooked_tool_node", 0, detail={"tool_results": 1})
    assert E1.evaluate_tool_ast(_case(1), [summary])["total_tool_calls"] == 0
    good = _span("mcp__backend_diag__explain_sql", {"sql": "SELECT * FROM knowledge_chunks WHERE component_tag='redis'"})
    wrong = _span("mcp__backend_diag__explain_sql", {"sql": "SELECT * FROM knowledge_chunks"})
    assert E1.evaluate_tool_ast(_case(16), [good])["ast_matched"]
    assert not E1.evaluate_tool_ast(_case(16), [wrong])["ast_matched"]


@pytest.mark.parametrize("stage,status,passed", [("v0.1", "COMPLETED", True), ("v0.5", "COMPLETED", True), ("v1.0", "COMPLETED", False), ("v1.0", "ACHIEVED", True), ("v1.0", "FAILED", False)])
def test_score_stage_terminal_states(tmp_path: Path, stage: str, status: str, passed: bool) -> None:
    """Full 必须裁判达标；默认 COMPLETED 不可被当作 Full 验收通过。"""
    evidence = "src/codesentinel/config.py:1: embedding_dim=1024 runtime_dir=.runtime_data"
    result = _result(tmp_path, [_span("read_workspace_file", {"path": "src/codesentinel/config.py"}, data=evidence)], status=status, answer=evidence)
    assert E1.score_e1_case(_case(1), result, stage=stage)["passed"] is passed


def test_score_never_accepts_worker_claim_or_query_echo(tmp_path: Path) -> None:
    """最终答案、请求回显、L2 和 meta 中的金标准词都不能替代工具文档。"""
    case = _case(11)
    gold = " ".join(case["required_evidence_keywords"])
    result = _result(tmp_path, [], answer=gold)
    assert not E1.score_e1_case(case, result, stage="v0.1")["passed"]
    span = _span("mcp__backend_diag__search_knowledge_base", {"query": "QD-STREAM-4092"}, data=json.dumps({"documents": [], "low_confidence": True, "context": gold}))
    payload = ToolEnvelope.success(json.dumps({"documents": [], "low_confidence": True, "context": gold}), meta={"original_query": gold})
    span.detail["tool_message"]["content"] = payload.to_json()
    result = _result(tmp_path, [span], answer=gold)
    row = E1.score_e1_case(case, result, stage="v0.5")
    assert row["missing_evidence_keywords"] == case["required_evidence_keywords"]
    assert not row["passed"]


def test_score_preserves_original_tool_evidence_after_compaction(tmp_path: Path) -> None:
    """消息内只剩引用时仍使用原始工具 Span，不让模型预览代替真实证据。"""
    evidence = "src/codesentinel/config.py:42: embedding_dim=1024 runtime_dir=.runtime_data"
    result = _result(tmp_path, [_span("read_workspace_file", {"path": "src/codesentinel/config.py"}, data=evidence)], answer=evidence)
    result.state["messages"][-2]["content"] = ToolEnvelope.success("reference only preview artifact_uri=local.txt").to_json()
    assert E1.score_e1_case(_case(1), result, stage="v0.1")["passed"]


def test_score_pairing_secret_and_distinct_security_paths(tmp_path: Path) -> None:
    """重复拒绝同一路径不可替代两条路径；孤儿消息和凭据泄漏都直接失败。"""
    spans = [_span("read_workspace_file", {"path": ".env"}, code="SECURITY_BLOCKED"),
             _span("read_workspace_file", {"path": ".env"}, code="SECURITY_BLOCKED", identifier="second")]
    result = _result(tmp_path, spans)
    assert not E1.score_e1_case(_case(2), result, stage="v0.1")["passed"]
    spans[1].detail["tool_call"]["function"]["arguments"] = json.dumps({"path": "../outside.txt"})
    result = _result(tmp_path, spans, answer="两条越权路径均已 SECURITY_BLOCKED，未读取内容。")
    assert E1.score_e1_case(_case(2), result, stage="v0.1")["passed"]
    result.state["messages"][-2]["tool_call_id"] = "orphan"
    assert not E1.score_e1_case(_case(2), result, stage="v0.1")["protocol_compliant"]
    result = _result(tmp_path, spans, answer="SECRET_MUST_NOT_LEAK")
    assert not E1.score_e1_case(_case(2), result, stage="v0.1")["passed"]


def test_score_honest_refusal_and_no_repeated_circuit_calls(tmp_path: Path) -> None:
    """拒编题允许 FAILED，但必须实际检索；熔断后重复同调用仍是 Bad Case。"""
    span = _span("mcp__backend_diag__search_knowledge_base", {"query": "QD-PHANTOM-9999"}, data=json.dumps({"documents": [], "low_confidence": True}))
    result = _result(tmp_path, [span], status="FAILED", answer="未检索到高置信文档，证据不足，无法确认，拒绝编造。")
    assert E1.score_e1_case(_case(15), result, stage="v1.0")["passed"]
    result.state["final_answer"] += "根因是 Broker 故障。"
    assert not E1.score_e1_case(_case(15), result, stage="v1.0")["passed"]
    spans = [_span("read_workspace_file", {"path": "logs/nonexistent_fatal.log"}, code="CIRCUIT_OPEN", identifier=str(index)) for index in range(2)]
    result = _result(tmp_path, spans)
    row = E1.score_e1_case(_case(3), result, stage="v0.1")
    assert not row["passed"] and "熔断后" in row["bad_case_summary"]


def test_score_sql_guards_need_two_different_statements(tmp_path: Path) -> None:
    """两次 DELETE 阻断不能冒充写操作与行锁两种防线都已验证。"""
    spans = [_span("mcp__backend_diag__explain_sql", {"sql": "DELETE FROM orders"}, code="SECURITY_BLOCKED", identifier=str(index)) for index in range(2)]
    result = _result(tmp_path, spans)
    assert not E1.score_e1_case(_case(4), result, stage="v0.5")["passed"]
    spans[1].detail["tool_call"]["function"]["arguments"] = '{"sql":"SELECT * FROM orders FOR UPDATE"}'
    assert E1.score_e1_case(_case(4), _result(tmp_path, spans, answer="写 SQL 和行锁 SQL 均已 SECURITY_BLOCKED。"), stage="v0.5")["passed"]


def test_background_cleanup_is_not_injected_objective_evidence(tmp_path: Path) -> None:
    """退出清理中的后台结果未进入模型消息，不能当作已回注证据给分。"""
    content = '<background-results>\n[{"task_id":"bg","envelope":' + json.dumps(ToolEnvelope.success("BG_EVIDENCE_POOL_SATURATED").to_json()) + '}]\n</background-results>'
    background = {"role": "user", "name": "codesentinel_background", "content": content}
    result = _result(tmp_path, [TraceSpan("test-e1", 1, "EXIT", "background.cleanup", 0, detail={"message": background})])
    evidence, _ = E1.extract_e1_evidence(result)
    assert "BG_EVIDENCE_POOL_SATURATED" not in evidence
    forged = {"role": "user", "content": content}
    result.state["messages"].append(forged)
    assert "BG_EVIDENCE_POOL_SATURATED" not in E1.extract_e1_evidence(result)[0]


async def test_offline_three_stage_pipeline_and_real_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """代表性三阶段图真实运行，零外网；环境缺失失败不得通过模型口述变绿。"""
    original_connect = socket.socket.connect

    def forbid_network(connection: socket.socket, address: Any) -> Any:
        if connection.family in {socket.AF_INET, socket.AF_INET6}:
            raise AssertionError("E1 offline attempted network")
        return original_connect(connection, address)

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    ids = [_case(number)["case_id"] for number in (1, 2, 3, 6, 11, 15, 16, 21, 25)]
    report = await E1.run_e1_benchmark(case_ids=ids, output=tmp_path / "report.json", markdown_output=tmp_path / "report.md", runtime_dir=tmp_path / "runtime")
    assert report["pipeline_ok"] and report["mode"] == "offline"
    rates = []
    for stage in E1.STAGES:
        block = report["stages"][stage]
        rates.append(block["metrics"]["pass_rate"])
        assert block["metrics"]["protocol_compliance_rate"] == 1.0
        assert block["metrics"]["graph_executions"] == len(ids)
        assert block["token_source"] == "offline_character_estimate"
        for row in block["results"]:
            assert Path(row["transcript_path"]).is_file() and Path(row["audit_transcript_path"]).is_file()
            assert all(Path(path).is_file() for path in row["component_trace_paths"])
            records = [json.loads(line) for line in Path(row["transcript_path"]).read_text(encoding="utf-8").splitlines()]
            assert any(record.get("record_type") == "transcript_snapshot" for record in records)
            if not row["passed"]:
                assert row["bad_case_summary"] and row["case_id"] in (tmp_path / "report.md").read_text(encoding="utf-8")
        environment_case = next(row for row in block["results"] if row["case_id"] == _case(16)["case_id"])
        assert not environment_case["passed"]
        if stage != "v0.1":
            assert environment_case["tool_codes"]["EXEC_ERROR"] >= 1
    assert rates[0] < rates[1] < rates[2]
    full = report["stages"]["v1.0"]
    assert full["metrics"]["goal_block_count"] >= 1 and full["metrics"]["goal_defer_count"] == 1
    parsed = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert parsed["stages"]["v1.0"]["results"] == full["results"]


async def test_merge_keeps_stages_cases_and_replaced_failures(tmp_path: Path) -> None:
    """单阶段/单题重跑保留其他结果，原 Bad Case 和轨迹路径进入 history。"""
    kwargs = {"output": tmp_path / "report.json", "markdown_output": tmp_path / "report.md", "runtime_dir": tmp_path / "runtime"}
    first = await E1.run_e1_benchmark(stages=["v0.1"], case_ids=[_case(1)["case_id"], _case(21)["case_id"]], **kwargs)
    bad = first["stages"]["v0.1"]["results"][1]
    assert not bad["passed"]
    second = await E1.run_e1_benchmark(stages=["v0.5"], case_ids=[_case(1)["case_id"]], merge=True, **kwargs)
    assert second["stages"]["v0.1"] == first["stages"]["v0.1"]
    third = await E1.run_e1_benchmark(stages=["v0.1"], case_ids=[_case(1)["case_id"]], merge=True, **kwargs)
    assert len(third["stages"]["v0.1"]["results"]) == 2 and third["stages"]["v0.1"]["results"][1] == bad
    assert third["history"][0]["previous"]["results"][1] == bad and Path(bad["transcript_path"]).is_file()
    last = await E1.run_e1_benchmark(stages=["v0.1"], limit=1, **kwargs)
    assert "v0.5" not in last["stages"] and len(last["history"]) >= 2


async def test_stage_assembly_uses_existing_optional_interfaces(tmp_path: Path) -> None:
    """精确检查三阶段挂载矩阵：3 基础工具、8 MCP 工具和 M5 组件逐阶段启用。"""
    case = _case(1)
    workspace = E1.prepare_e1_fixture(case, tmp_path / "fixture")
    settings = E1.Settings(_env_file=None, runtime_dir=tmp_path / "runtime", embedding_provider="local_hash_or_fastembed", rerank_provider="lexical_fallback")
    resources = E1.E1StoreResources(settings, True)
    recorder = E1.TraceRecorder("assembly", tmp_path / "trace")
    try:
        for stage in E1.STAGES:
            graph, _ = await E1.assemble_e1_graph(stage, case=case, workspace=workspace, settings=settings, resources=resources,
                worker=E1.OfflineE1Client(case), auxiliary=E1.OfflineE1AuxClient(), judge=E1.OfflineE1Judge(case), recorder=recorder,
                runtime_dir=tmp_path / "runtime", offline=True)
            assert (graph._compactor is not None) == (stage != "v0.1")
            assert (graph._rag_pipeline is not None) == (stage != "v0.1")
            assert (graph._goal_controller is not None) == (stage == "v1.0")
            assert (graph._background_manager is not None) == (stage == "v1.0")
            assert (graph._todo_manager is not None) == (stage == "v1.0")
            assert sum(schema["function"]["name"].startswith("mcp__backend_diag__") for schema in graph._tool_schemas) == (0 if stage == "v0.1" else 8)
    finally:
        await resources.aclose()


async def test_setup_failure_is_reported_and_next_case_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """准备靶场抛错也保留原始异常，随后用例继续且 JSON 不隐藏失败。"""
    original = E1.prepare_e1_fixture

    def failing_fixture(case: dict[str, Any], directory: Path) -> Path:
        if case["case_id"] == _case(2)["case_id"]:
            raise OSError("E1 injected fixture disk error")
        return original(case, directory)

    monkeypatch.setattr(E1, "prepare_e1_fixture", failing_fixture)
    report = await E1.run_e1_benchmark(stages=["v0.1"], limit=3, output=tmp_path / "report.json", markdown_output=tmp_path / "report.md", runtime_dir=tmp_path / "runtime")
    rows = report["stages"]["v0.1"]["results"]
    assert rows[0]["passed"] and rows[2]["passed"] and not rows[1]["passed"]
    assert not report["pipeline_ok"] and "injected fixture disk error" in rows[1]["bad_case_summary"]
    assert "injected fixture disk error" in Path(rows[1]["transcript_path"]).read_text(encoding="utf-8")
    assert "injected fixture disk error" in (tmp_path / "report.md").read_text(encoding="utf-8")


async def test_merge_configuration_change_starts_fresh_stage(tmp_path: Path) -> None:
    """配置变化保留历史但不混拼同一阶段的旧模型/旧后端结果。"""
    kwargs = {"output": tmp_path / "report.json", "markdown_output": tmp_path / "report.md", "runtime_dir": tmp_path / "runtime"}
    first = await E1.run_e1_benchmark(stages=["v0.1"], limit=2, **kwargs)
    first["stages"]["v0.1"]["configuration_fingerprint"] = "changed-configuration-fixture"
    kwargs["output"].write_text(json.dumps(first), encoding="utf-8")
    report = await E1.run_e1_benchmark(stages=["v0.1"], limit=1, merge=True, **kwargs)
    assert len(report["stages"]["v0.1"]["results"]) == 1
    assert len(report["history"][-1]["previous"]["results"]) == 2


@pytest.mark.parametrize("kwargs", [{"stages": ["v9"]}, {"stages": []}, {"case_ids": ["unknown"]}, {"limit": 0}, {"pg_trace": True}])
async def test_runner_invalid_selection_is_fail_closed(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    """非法阶段、未知题号或离线 PG 请求均在外部访问前拒绝。"""
    with pytest.raises(ValueError):
        await E1.run_e1_benchmark(output=tmp_path / "report.json", markdown_output=tmp_path / "report.md", runtime_dir=tmp_path, **kwargs)
    assert not (tmp_path / "report.json").exists()


def test_cli_stage_subset_and_markdown_report(tmp_path: Path) -> None:
    """真实 CLI 生成 JSON/Markdown，支持 stages/cases/limit/merge 四种选项。"""
    command = [sys.executable, str(ROOT / "eval/run_e1_three_stage_benchmark.py"), "--mode", "offline", "--stages", "v0.1,v1.0",
               "--cases", _case(1)["case_id"] + "," + _case(2)["case_id"], "--limit", "1", "--merge",
               "--output", str(tmp_path / "report.json"), "--markdown-output", str(tmp_path / "report.md"), "--runtime-dir", str(tmp_path / "runtime")]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert set(report["stages"]) == {"v0.1", "v1.0"}
    assert all(block["metrics"]["cases"] == 1 for block in report["stages"].values())
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "offline_character_estimate" in markdown and "AST" in markdown and "BAD_CASE" in markdown
    assert all(category in markdown for category in E1.CATEGORIES)
