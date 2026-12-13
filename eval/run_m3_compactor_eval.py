"""M3 离线 60 轮压测、单次自愈专项与六题真实工具复测；live 才有真实 Token。"""

import argparse
import asyncio
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat

from codesentinel.config import get_settings
from codesentinel.graph.mvp_graph import MvpDiagnosticGraph
from codesentinel.harness.compactor import ContextCompactor, estimate_messages_chars, validate_message_pairing
from codesentinel.harness.protocol import ToolEnvelope
from codesentinel.llm.client import ChatResult, DeepSeekChatClient, PromptTooLongError
from run_v01_baseline import OfflineBaselineClient, percentile, prepare_fixture, score_result


def _reply(text: str | None = None, calls: list[dict[str, Any]] | None = None) -> ChatResult:
    """构造离线模型响应；零用量表示未请求真实 API，不伪报真实消费。"""
    return {"assistant": {"role": "assistant", "content": text, "tool_calls": calls or []},
            "finish_reason": "tool_calls" if calls else "stop",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def _call(call_id: str, name: str = "read_workspace_file", **args: Any) -> dict[str, Any]:
    """构造实际协议调用，工具 handler 仍走 M2 HookBus 与真实文件操作。"""
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class _AuditedCompactor(ContextCompactor):
    """压测专用观察器：逐次检查 L2 滞回与 L3 未读豁免，不改压缩算法。"""

    def __init__(self, directory: Path) -> None:
        """使用隔离运行目录并初始化违规计数。"""
        super().__init__(task_outputs_dir=directory / ".task_outputs", transcripts_dir=directory / ".transcripts")
        self.micro_count = 0
        self.hysteresis_violations = 0
        self.unseen_violations = 0

    def snip_compact(
        self, messages: Sequence[dict[str, Any]], *, session_id: str,
    ) -> tuple[list[dict[str, Any]], Path | None]:
        """滞回区间严格不裁剪，普通双消息工具组跨上界后应回到目标以下。"""
        result, archive = super().snip_compact(messages, session_id=session_id)
        if len(messages) <= self.config.snip_trigger_messages:
            self.hysteresis_violations += int(archive is not None or result != messages)
        elif archive is not None:
            assert len(result) <= self.config.snip_target_messages
        assert self.hysteresis_violations == 0
        return result, archive

    def micro_compact(self, messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """逐条比较最后 assistant 后的工具正文，防止未读结果被误折叠。"""
        result, count = super().micro_compact(messages)
        last = max((index for index, message in enumerate(messages) if message["role"] == "assistant"), default=-1)
        for index, message in enumerate(messages):
            if message["role"] == "tool" and (last < 0 or index > last):
                self.unseen_violations += int(message != result[index])
        assert self.unseen_violations == 0
        self.micro_count += count
        return result, count


class _OverflowClient:
    """离线故障注入：首次超窗后成功，或连续超窗；不模拟生产诊断工具。"""

    def __init__(self, always_fail: bool) -> None:
        """记录所有模型请求，便于核对重试次数、配对与缩窗结果。"""
        self.always_fail = always_fail
        self.requests: list[list[dict[str, Any]]] = []

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """每轮脚本至多消耗两次请求；多调用会被专项断言揭示。"""
        validate_message_pairing(messages)
        self.requests.append(deepcopy(messages))
        if self.always_fail or len(self.requests) == 1:
            raise PromptTooLongError("M3 离线超窗故障注入")
        return _reply("超窗自愈后正常停止；未执行生产诊断。")


async def run_reactive_checks(runtime_dir: Path) -> dict[str, Any]:
    """运行真实图的首次超窗成功与二次超窗失败专项，核验完整失败现场。"""
    checks: list[dict[str, Any]] = []
    workspace = runtime_dir / "reactive_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    for always_fail in (False, True):
        client = _OverflowClient(always_fail)
        compactor = ContextCompactor(
            task_outputs_dir=runtime_dir / ".task_outputs", transcripts_dir=runtime_dir / ".transcripts",
        )
        result = await MvpDiagnosticGraph(
            client, workspace, transcripts_dir=runtime_dir / ".transcripts", compactor=compactor,
        ).arun("诊断目标与背景\n" + "实际用户背景内容\n" * 6000,
               session_id=f"m3_reactive_{int(always_fail)}_{uuid4().hex[:12]}")
        assert len(client.requests) == 2
        assert estimate_messages_chars(client.requests[1]) < estimate_messages_chars(client.requests[0])
        assert result.status == ("ERROR" if always_fail else "COMPLETED")
        assert result.state["last_error"] == ("PROMPT_TOO_LONG" if always_fail else "")
        assert sum(span.action_name == "reactive_compact" for span in result.trace_spans) == 1
        records = [json.loads(line) for line in result.transcript_path.read_text(encoding="utf-8").splitlines()]
        failures = [record for record in records if record.get("stage") == "WORKER_LLM" and record["is_error"]]
        assert len(failures) == (2 if always_fail else 1)
        assert failures[0]["detail"]["request_messages"] == client.requests[0]
        checks.append({"always_fail": always_fail, "status": result.status, "requests": len(client.requests),
                       "failure_spans": len(failures), "transcript_path": str(result.transcript_path)})
    return {"passed": True, "checks": checks}


async def run_stress(runtime_dir: Path) -> dict[str, Any]:
    """连续注入 60 轮大工具信封，强校验每一轮的配对、红线、字符预算和豁免。"""
    directory = runtime_dir / "m3_stress" / uuid4().hex
    compactor = _AuditedCompactor(directory)
    pinned = [{"role": "system", "content": "[L1 安全红线]\n仅允许真实只读证据，禁止越界与伪造。"},
              {"role": "system", "content": "[L1 输出契约]\n失败须留痕；工具调用必须配对。"}]
    pinned_bytes = json.dumps(pinned, ensure_ascii=False).encode("utf-8")
    messages = deepcopy(pinned) + [{"role": "user", "content": "持续诊断 60 轮日志。"}]
    raw_chars = 0
    peak_chars = 0
    stages = {name: 0 for name in ("L1_PERSIST", "L2_SNIP", "L3_MICRO", "L4_SUMMARY")}
    persisted = 0
    rows: list[dict[str, Any]] = []
    for turn in range(1, 61):
        call_id = f"stress_{turn}"
        content = ToolEnvelope.success(
            f"logs/stress.log:{turn}: INFO " + "x" * 36_000 + "\nERROR tail-evidence\n"
        ).to_json()
        raw_chars += len(content)
        messages += [{"role": "assistant", "content": None,
                      "tool_calls": [_call(call_id, path="logs/stress.log")]},
                     {"role": "tool", "tool_call_id": call_id, "content": content}]
        result = await compactor.compact(messages, session_id="m3_stress")
        messages = result.messages
        validate_message_pairing(messages)
        assert json.dumps(messages[:len(pinned)], ensure_ascii=False).encode("utf-8") == pinned_bytes
        assert result.chars_after <= compactor.config.context_char_limit
        # 本轮未读输出必须仍有真实预览，不能仅剩旧结果占位符。
        unseen = ToolEnvelope.from_json(messages[-1]["content"])
        assert unseen is not None and not unseen.meta.get("micro_compacted") and "logs/stress.log" in unseen.data
        peak_chars = max(peak_chars, result.chars_after)
        persisted += len(result.persisted_uris)
        for stage in result.stages_applied:
            stages[stage] += 1
        rows.append({"turn": turn, "messages_before": result.messages_before, "messages_after": result.messages_after,
                     "chars_after": result.chars_after, "stages_applied": list(result.stages_applied)})
    assert raw_chars > 2_100_000 and persisted == 60
    return {
        "version": "v0.3", "mode": "stress", "pipeline_ok": True, "turns": 60,
        "raw_tool_chars": raw_chars, "peak_context_chars": peak_chars,
        "raw_to_peak_ratio": raw_chars / peak_chars, "persisted_files": persisted,
        "stage_counts": stages, "micro_folded_results": compactor.micro_count,
        "pairing_violations": 0, "system_mutations": 0,
        "hysteresis_violations": compactor.hysteresis_violations,
        "unseen_violations": compactor.unseen_violations,
        "reactive": await run_reactive_checks(directory), "rounds": rows,
    }


class OfflineM3Client(OfflineBaselineClient):
    """离线大日志题显式模拟遵循预览提示的模型；真实 grep 取得隐藏行，不伪造证据。"""

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """仅大日志第二次请求改为真实精确检索；其余五题复用 v0.1 离线脚本。"""
        if self.case_id == "v01_04_large_log_bloat" and self.calls == 1:
            self.calls += 1
            response = _reply(calls=[_call("m3_targeted_grep", "grep_logs", path="logs/large.log", pattern="SLOW_SQL|ERROR")])
            prompt = max(1, estimate_messages_chars(messages) // 4)
            completion = max(1, len(json.dumps(response["assistant"], ensure_ascii=False)) // 4)
            response["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
            return response
        return await super().chat_with_tools(messages, tools, temperature, max_tokens, response_format)


async def run_baseline(mode: str, output: Path, runtime_dir: Path) -> dict[str, Any]:
    """复测原六题，保留无知识和早停 Bad Case；报告工具证据、压缩与真实 Token 来源。"""
    if mode not in {"baseline-offline", "baseline-live"}:
        raise ValueError("未知基准模式")
    live = mode == "baseline-live"
    cases = json.loads((ROOT / "eval/cases_v01.json").read_text(encoding="utf-8"))
    run_id = uuid4().hex
    rows: list[dict[str, Any]] = []
    live_client = DeepSeekChatClient(get_settings()) if live else None
    try:
        for case in cases:
            workspace = prepare_fixture(case, runtime_dir / "m3_baseline_fixtures" / run_id)
            client = live_client if live_client is not None else OfflineM3Client(case["case_id"])
            compactor = ContextCompactor(
                task_outputs_dir=runtime_dir / ".task_outputs", transcripts_dir=runtime_dir / ".transcripts",
                llm_client=live_client,
            )
            result = await MvpDiagnosticGraph(
                client, workspace, skills_dir=ROOT / "skills", transcripts_dir=runtime_dir / ".transcripts",
                max_turns=8, compactor=compactor,
            ).arun(case["prompt"], session_id=f"m3_{run_id[:10]}_{case['case_id']}")
            row = score_result(case, result)
            row["context_compacted"] = any(
                span.stage == "COMPACT" and span.detail.get("stages_applied") for span in result.trace_spans
            )
            row["compact_spans"] = [span.to_dict() for span in result.trace_spans if span.stage == "COMPACT"]
            # L4 的模型用量独立记在压缩归档，必须计入报告，避免低报真实开销。
            archives = {span.detail["archive_path"] for span in result.trace_spans
                        if span.stage == "COMPACT" and span.detail.get("archive_path")}
            summary_prompt = summary_completion = 0
            for archive in archives:
                for line in Path(archive).read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    usage = record.get("detail", {}).get("response", {}).get("usage", {})
                    summary_prompt += usage.get("prompt_tokens", 0)
                    summary_completion += usage.get("completion_tokens", 0)
            row["summary_tokens"] = summary_prompt + summary_completion
            row["prompt_tokens"] += summary_prompt
            row["completion_tokens"] += summary_completion
            row["total_tokens"] += row["summary_tokens"]
            rows.append(row)
    finally:
        if live_client is not None:
            await live_client.aclose()
    valid = sum(row["valid_protocol_messages"] for row in rows)
    count = sum(row["protocol_messages"] for row in rows)
    pipeline_ok = len(rows) == 6 and valid == count and all(Path(row["transcript_path"]).is_file() for row in rows)
    if not live:
        pipeline_ok = pipeline_ok and all(row["passed"] for row in rows[:4]) and all(not row["passed"] for row in rows[4:])
    else:
        pipeline_ok = pipeline_ok and all(row["status"] == "COMPLETED" for row in rows)
    report = {
        "version": "v0.3", "mode": "live" if live else "offline", "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "pipeline_ok": pipeline_ok,
        "measurement_notice": (
            "真实 API 用量（含 L4 摘要）与本机耗时；六题有限样本，Bad Case 如实保留。" if live else
            "离线脚本模拟模型遵循预览后检索，工具真实执行；Token 为字符估算，不是模型实测或同策略因果对比。"
        ),
        "metrics": {"cases": len(rows), "passed": sum(row["passed"] for row in rows),
                    "pass_rate": sum(row["passed"] for row in rows) / len(rows),
                    "protocol_compliance_rate": valid / count if count else 1.0,
                    "total_tokens": sum(row["total_tokens"] for row in rows),
                    "token_source": "api_usage" if live else "offline_character_estimate",
                    "latency_p50_ms": percentile([row["duration_ms"] for row in rows], .5),
                    "latency_p95_ms": percentile([row["duration_ms"] for row in rows], .95)},
        "results": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def print_comparison(report: dict[str, Any], baseline: Path) -> None:
    """按题比较已存在的 v0.1 报告，明确异模式 Token 不可作为真实压缩成效。"""
    print(report["measurement_notice"])
    previous = json.loads(baseline.read_text(encoding="utf-8")) if baseline.is_file() else {}
    old_rows = {row["case_id"]: row for row in previous.get("results", [])}
    if previous and previous.get("mode") != report["mode"]:
        print("注意：v0.1 与本次模式不同，Token 列仅展示各自记录，不构成真实性能对比。")
    print("\n| case_id | 状态/证据验收 | v0.1 字符峰值 → M3 | v0.1 Tokens → M3 |\n|---|---|---:|---:|")
    for row in report["results"]:
        old = old_rows.get(row["case_id"], {})
        case_id = row["case_id"]
        label = f"**{case_id}**" if case_id == "v01_04_large_log_bloat" else case_id
        print(f"| {label} | {row['status']}/{'PASS' if row['passed'] else 'BAD_CASE'} "
              f"| {old.get('max_request_context_chars', '—')} → {row['max_request_context_chars']} "
              f"| {old.get('total_tokens', '—')} → {row['total_tokens']} |")
        if row["bad_case_summary"]:
            print("  Bad Case: " + row["bad_case_summary"])


def main() -> int:
    """默认离线压测；命令退出码只报告管线验收，题目失败另按真实证据列出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stress", "baseline-offline", "baseline-live"), default="stress")
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / ".runtime_data")
    parser.add_argument("--output", type=Path, default=ROOT / "eval/reports/v03_m3_compacted.json")
    parser.add_argument("--baseline", type=Path, default=ROOT / "eval/reports/v01_mvp_baseline.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if args.mode == "stress":
        report = asyncio.run(run_stress(args.runtime_dir))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        report = asyncio.run(run_baseline(args.mode, args.output, args.runtime_dir))
        print_comparison(report, args.baseline)
        print(f"报告: {args.output.resolve()}")
    return 0 if report["pipeline_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
