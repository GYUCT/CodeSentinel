"""M5 三种可靠性实验；离线模型明确标注为脚本，真实文件/Git/图与归档始终执行。"""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat

from codesentinel.config import get_settings
from codesentinel.graph.mvp_graph import CodeSentinelGraph, MvpRunResult
from codesentinel.graph.mvp_tools import build_mvp_tool_bundle
from codesentinel.harness.compactor import ContextCompactor
from codesentinel.harness.goal import GoalController, GoalEvaluator
from codesentinel.harness.protocol import ToolEnvelope, execute_tool_call_with_envelope
from codesentinel.harness.security import build_default_security_hooks
from codesentinel.harness.trace import TraceRecorder
from codesentinel.llm.client import ChatResult, DeepSeekChatClient
from codesentinel.runtime.background import BackgroundTaskManager
from codesentinel.runtime.workflow import WorkflowPartialFailureError, WorkflowRuntime, WorkflowStep


BEFORE = """// 券达锁与事务审计：可复现故障注入样本，并非历史 PR 或已验证生产故障。
class VoucherOrderService {
    public void createOrder(Long userId) {
        RLock lock = redisson.getLock("order:" + userId);
        lock.lock();
        try { transactionalWriter.writeOrder(userId); }
        finally { lock.unlock(); }
    }
}
"""
AFTER = """// 券达锁与事务审计：可复现故障注入样本，并非历史 PR 或已验证生产故障。
class VoucherOrderService {
    @Transactional
    public void createOrder(Long userId) {
        RLock lock = redisson.getLock("order:" + userId);
        lock.lock();
        try { orderMapper.insert(userId); }
        finally { lock.unlock(); } // 事务代理在方法返回后提交，解锁先于提交
    }
}
"""


def _reply(content: str | None, calls: list[dict[str, Any]] | None = None) -> ChatResult:
    return {"assistant": {"role": "assistant", "content": content, "tool_calls": calls or []},
            "finish_reason": "tool_calls" if calls else "stop",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def _read_call(identifier: str) -> dict[str, Any]:
    return {"id": identifier, "type": "function", "function": {"name": "read_workspace_file", "arguments": json.dumps({"path": "VoucherOrderService.java"})}}


def prepare_fixture(runtime_dir: Path, identifier: str) -> tuple[Path, str]:
    """写入前后两个真实文件并运行 git diff --no-index，生成可审计故障差异。"""
    directory = runtime_dir / "m5_demo" / identifier
    (directory / "before").mkdir(parents=True, exist_ok=True)
    (directory / "after").mkdir(parents=True, exist_ok=True)
    before = directory / "before" / "VoucherOrderService.java"
    after = directory / "after" / "VoucherOrderService.java"
    before.write_text(BEFORE, encoding="utf-8")
    after.write_text(AFTER, encoding="utf-8")
    process = subprocess.run(["git", "--no-pager", "diff", "--no-index", "--no-ext-diff", "--no-textconv", "--", str(before), str(after)],
                             capture_output=True, text=True, encoding="utf-8", timeout=15)
    if process.returncode != 1 or not process.stdout.strip():
        raise RuntimeError(f"真实 Git 差异生成失败: {process.returncode}: {process.stderr}")
    (directory / "injected-pr.diff").write_text(process.stdout, encoding="utf-8")
    return after.parent, process.stdout


async def journal_demo(runtime_dir: Path) -> dict[str, Any]:
    """先注入第三路崩溃，随后全新 Runtime 验证前两路零调用续跑。"""
    run_id = f"m5_journal_{uuid4().hex[:16]}"
    workspace, diff_text = prepare_fixture(runtime_dir, run_id)
    calls: Counter[str] = Counter()
    crash = True
    labels = ["lock_tx_audit", "sql_index_audit", "security_idempotency_audit"]

    def steps() -> list[WorkflowStep]:
        """两次构造相同语义步骤，完成顺序不参与缓存键。"""
        def build(label: str) -> WorkflowStep:
            """绑定当前维度，避免闭包捕获最后一次循环标签。"""
            prompt = f"{label}\n{diff_text}"

            async def execute() -> tuple[Any, int]:
                """以显式离线计费与真实文件读取复现并发失败时序。"""
                calls[label] += 1
                if label == labels[2] and crash:
                    raise RuntimeError("M5 injected network 503 before other branches finish")
                await asyncio.sleep(0.03 if label == labels[0] else 0.05)
                source = (workspace / "VoucherOrderService.java").read_text(encoding="utf-8")
                return {"offline_scripted_audit": True, "label": label, "source": source, "diff": diff_text}, 100
            return WorkflowStep("pr_audit", label, prompt, {"type": "object"}, execute)
        return [build(label) for label in labels]

    first = WorkflowRuntime(run_id, journal_dir=runtime_dir / ".journals")
    try:
        await first.run_parallel(steps())
        raise AssertionError("首轮必须触发部分失败")
    except WorkflowPartialFailureError as error:
        assert set(error.succeeded) == set(labels[:2])
        assert len(json.loads(error.journal_path.read_text(encoding="utf-8"))["entries"]) == 2
    counts_before = dict(calls)
    crash = False
    second = WorkflowRuntime(run_id, journal_dir=runtime_dir / ".journals")
    results = await second.run_parallel(steps())
    assert len(results) == 3 and second.status == "COMPLETED"
    assert second.journal.hits == 2 and second.journal.misses == 1
    assert second.budget.used == 100 and second.journal.saved_tokens == 200
    assert all(calls[label] == counts_before[label] for label in labels[:2])
    return {"passed": True, "run_id": run_id, "journal_path": str(second.journal.path), "failure_drain_entries": 2,
            "resumed_cache_hits": second.journal.hits, "resumed_calls": {label: calls[label] - counts_before[label] for label in labels},
            "resumed_tokens": second.budget.used, "saved_tokens": second.journal.saved_tokens,
            "token_measurement": "offline synthetic accounting; no LLM requests", "fixture_source": "explicit injected Java PR, actual files + git diff --no-index",
            "trace_paths": [str(first.recorder.transcript_path), str(second.recorder.transcript_path)]}


class ExperimentWorker:
    """仅首轮注入偷懒早停；离线后续脚本，Live 后续真实 DeepSeek。"""

    def __init__(self, live_client: DeepSeekChatClient | None, background: BackgroundTaskManager | None, workspace: Path) -> None:
        """每个实验独立计数，不共享 Worker 历史。"""
        self._live = live_client
        self._background = background
        self._workspace = workspace
        self.calls = 0
        self._schemas, self._handlers = build_mvp_tool_bundle(workspace)

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096, response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """故障注入不冒充模型消费；补证工具始终经真实 Hook 与文件探针。"""
        self.calls += 1
        if self.calls == 1:
            if self._background is not None:
                async def slow_probe() -> ToolEnvelope:
                    """延迟调用真实只读文件工具，执行全过程经过 HookBus。"""
                    await asyncio.sleep(0.1)
                    _, envelope = await execute_tool_call_with_envelope(
                        _read_call("background-probe"), self._handlers, build_default_security_hooks(self._workspace),
                    )
                    return envelope
                self._background.submit("真实 Java 文件慢探针", slow_probe)
            return _reply("无异常，无需继续排查。（实验注入：未经工具查证的偷懒结论）")
        if self._live is not None:
            return await self._live.chat_with_tools(messages, tools, temperature, max_tokens, response_format)
        if self._background is None and self.calls == 2:
            return _reply(None, [_read_call("real-source")])
        return _reply("VoucherOrderService.java:3 的 @Transactional 由代理在方法返回后提交；第8行 finally 中先 unlock，存在释放锁到事务提交的窗口。建议外层持锁包住独立事务 Writer 调用，待事务提交后再释放锁。")


class OfflineJudge:
    """只用于离线门禁流程验证，不能将脚本通过率解释为真实模型质量。"""

    def __init__(self) -> None:
        """统计每次独立零工具请求。"""
        self.calls = 0
        self.all_tools_empty = True

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096, response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """只判断真实工具证据是否进入裁判请求，所有 Token 记为零。"""
        self.calls += 1
        self.all_tools_empty = self.all_tools_empty and tools == []
        assert tools == []
        payload = json.loads(str(messages[-1]["content"]))
        has_evidence = bool(payload["objective_evidence"])
        return _reply(json.dumps({"ok": has_evidence, "impossible": False,
                                 "reason": "真实源码证据已到达" if has_evidence else "缺少 Java 源码与具体行号，请先读取 VoucherOrderService.java"}, ensure_ascii=False))


def _summarize(result: MvpRunResult) -> dict[str, Any]:
    judges = [span for span in result.trace_spans if span.stage == "GOAL_JUDGE"]
    return {"status": result.status, "actions": [span.detail.get("action") for span in judges],
            "judge_tokens": [span.token_delta for span in judges], "trace_path": str(result.transcript_path),
            "background_notices_injected": result.state.get("background_notices_injected", 0),
            "prompt_tokens": result.state["prompt_tokens"], "completion_tokens": result.state["completion_tokens"]}


async def goal_demo(runtime_dir: Path, live: bool) -> dict[str, Any]:
    """A 验证打回补证，B 验证零裁判 Token DEFER 后安全点回注。"""
    identifier = f"m5_goal_{uuid4().hex[:16]}"
    workspace, _ = prepare_fixture(runtime_dir, identifier)
    clients: list[DeepSeekChatClient] = []
    try:
        worker_live = DeepSeekChatClient() if live else None
        if worker_live is not None:
            clients.append(worker_live)
        judge_live = DeepSeekChatClient(get_settings().model_copy(update={"llm_model": get_settings().llm_judge_model})) if live else None
        if judge_live is not None:
            clients.append(judge_live)
        outcomes: dict[str, Any] = {}
        for label, background in (("A", None), ("B", BackgroundTaskManager())):
            judge = judge_live or OfflineJudge()
            worker = ExperimentWorker(worker_live, background, workspace)
            graph = CodeSentinelGraph(worker, workspace, max_turns=8, transcripts_dir=runtime_dir / ".transcripts",
                                      background_manager=background, goal_controller=GoalController(GoalEvaluator(judge)),
                                      compactor=ContextCompactor(task_outputs_dir=runtime_dir / ".task_outputs", transcripts_dir=runtime_dir / ".transcripts"))
            result = await graph.arun("审计券达 VoucherOrderService.java 的事务与 Redisson 解锁顺序，引用真实行号并提供修复建议。",
                                      session_id=f"{identifier}_{label}")
            summary = _summarize(result)
            assert result.status == "ACHIEVED", summary
            if label == "A":
                assert summary["actions"][0] == "block" and summary["actions"][-1] == "achieved"
            else:
                assert summary["actions"][0] == "defer" and summary["judge_tokens"][0] == 0
                assert summary["background_notices_injected"] == 1
            outcomes[label] = summary
        return {"passed": True, "live": live, "model_measurement": "real DeepSeek after injected first-turn stop" if live else "offline scripted models; zero model Token",
                "fixture_source": "explicit Java fault injection, real read-only file probe", "experiments": outcomes}
    finally:
        for client in clients:
            await client.aclose()


async def run(mode: str, runtime_dir: Path, report_path: Path) -> bool:
    """汇总各模式结果；失败也记录 Trace 和报告，绝不擦除旧模式现场。"""
    settings = get_settings()
    settings.runtime_dir = runtime_dir.resolve()
    settings.ensure_runtime_dirs()
    recorder = TraceRecorder(f"m5_demo_{uuid4().hex[:16]}", runtime_dir / ".transcripts")
    try:
        outcome = await journal_demo(runtime_dir) if mode == "journal-crash-recovery" else await goal_demo(runtime_dir, mode == "goal-gate-live")
    except BaseException as error:
        recorder.record_span(0, "EXIT", "m5.demo.failure", duration_ms=0, is_error=True, detail={"mode": mode, "error_type": type(error).__name__, "error": str(error)})
        recorder.save_transcript_snapshot(status="FAILED", messages=[], error=str(error), meta={"mode": mode})
        outcome = {"passed": False, "error_type": type(error).__name__, "error": str(error), "failure_trace": str(recorder.transcript_path)}
        if not isinstance(error, Exception):
            raise
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"module": "M5", "modes": {}}
    report["modes"][mode] = {"updated_at": datetime.now(timezone.utc).isoformat(), **outcome}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mode": mode, "report_path": str(report_path), **outcome}, ensure_ascii=False))
    return bool(outcome["passed"])


def main() -> int:
    """命令行仅提供 M5 三种模式，不生成 E1 题集或评测业务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["journal-crash-recovery", "goal-gate-offline", "goal-gate-live"])
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / ".runtime_data")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "reports" / "m5_reliability_report.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return 0 if asyncio.run(run(args.mode, args.runtime_dir, args.output)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
