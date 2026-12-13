"""原生诊断闭环；默认保留旧版本，可选挂载 M3/M4 与 M5 后台和独立裁判。"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import inspect
from time import perf_counter
from typing import Any, Literal, cast
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from codesentinel.graph.mvp_tools import build_mvp_tool_bundle
from codesentinel.graph.state import CodeSentinelState
from codesentinel.harness.circuit_breaker import ToolCircuitBreaker
from codesentinel.harness.compactor import CompactionResult, ContextCompactor
from codesentinel.harness.hooks import HookBus, ToolHandler
from codesentinel.harness.goal import GoalController
from codesentinel.harness.todo import TodoManager
from codesentinel.harness.protocol import (
    DEFAULT_L1_IMMUTABLE_BOUNDARY, LayeredSystemPrompt, ToolEnvelope,
    execute_tool_call_with_envelope,
)
from codesentinel.harness.security import build_default_security_hooks, protect_runtime_dirs
from codesentinel.harness.skills import SkillLoader
from codesentinel.harness.subagent import ChatClientProtocol, _prepare_assistant
from codesentinel.harness.trace import TraceRecorder, TraceSpan
from codesentinel.llm.client import PromptTooLongError
from codesentinel.mcp.registry import build_backend_diag_hook_bus
from codesentinel.rag.retriever import CorrectiveRagPipeline, should_trigger_rag
from codesentinel.runtime.background import BackgroundTaskManager, BackgroundTaskNotice, format_notices_message
from codesentinel.runtime.workflow import BudgetExceededError, TokenBudget, diagnostic_budget, diagnostic_chat

EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

_ARTIFACT_SCHEMA = {
    "type": "function", "function": {
        "name": "read_artifact_slice",
        "description": "只读本会话归档正文。按行号（1 起）和字面子串筛选，再按字符 offset 翻页，续读用 meta.next_offset。",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["artifact_id"],
                       "properties": {"artifact_id": {"type": "string"},
                                      "start_line": {"type": "integer", "minimum": 1},
                                      "end_line": {"type": "integer", "minimum": 1},
                                      "pattern": {"type": "string", "maxLength": 256},
                                      "offset": {"type": "integer", "minimum": 0},
                                      "limit": {"type": "integer", "minimum": 1, "maximum": 4000}}},
    },
}


@dataclass(frozen=True)
class MvpRunResult:
    """终态、完整证据文件与统计快照；COMPLETED 只表示模型停止，不代表裁判验收通过。"""

    state: CodeSentinelState
    trace_spans: list[TraceSpan]
    transcript_path: Path
    circuit_open_count: int
    duration_ms: float
    pg_spans_written: int = 0

    @property
    def status(self) -> str:
        """返回最小图的最终执行状态。"""
        return self.state["status"]

    @property
    def final_answer(self) -> str:
        """返回模型自然结束时的原始结论，不额外调用裁判润色。"""
        return self.state["final_answer"]


class MvpDiagnosticGraph:
    """原生节点形成有限闭环；同实例串行运行，新会话重置熔断和压缩标记。"""

    def __init__(
        self, llm_client: ChatClientProtocol, workspace_root: Path,
        skills_dir: Path | None = None, transcripts_dir: Path | None = None,
        max_turns: int = 8, hook_bus: HookBus | None = None,
        circuit_breaker: ToolCircuitBreaker | None = None,
        compactor: ContextCompactor | None = None,
        rag_pipeline: CorrectiveRagPipeline | None = None,
        extra_tool_schemas: list[dict[str, Any]] | None = None,
        extra_tool_handlers: Mapping[str, ToolHandler] | None = None,
        background_manager: BackgroundTaskManager | None = None,
        todo_manager: TodoManager | None = None,
        goal_controller: GoalController | None = None,
        background_wait_timeout: float = 15.0,
        event_callback: EventCallback | None = None,
        enable_rag_intent_gate: bool = True,
    ) -> None:
        """复用既有协议与只读工具；max_turns 限制逻辑轮次，每轮至多额外自愈一次。"""
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns 必须为正整数")
        self._llm_client = llm_client
        self._workspace = workspace_root.resolve()
        self._max_turns = max_turns
        self._transcripts_dir = transcripts_dir
        self._compactor = compactor
        self._rag_pipeline = rag_pipeline
        self._enable_rag_intent_gate = enable_rag_intent_gate
        if background_wait_timeout <= 0:
            raise ValueError("background_wait_timeout 必须大于零")
        self._background_manager = background_manager
        self._todo_manager = todo_manager
        self._goal_controller = goal_controller
        self._background_wait_timeout = background_wait_timeout
        self._event_callback = event_callback
        self._m4_enabled = rag_pipeline is not None or extra_tool_handlers is not None or extra_tool_schemas is not None
        if hook_bus is not None:
            self._hook_bus = hook_bus
        elif extra_tool_handlers is not None and "mcp__backend_diag__search_knowledge_base" in extra_tool_handlers:
            self._hook_bus = build_backend_diag_hook_bus(self._workspace)
        else:
            self._hook_bus = build_default_security_hooks(self._workspace)
        self._breaker = circuit_breaker if circuit_breaker is not None else ToolCircuitBreaker()
        self._breaker.attach_to(self._hook_bus)
        self._tool_schemas, self._tool_handlers = build_mvp_tool_bundle(self._workspace)
        if compactor is not None:
            self._tool_schemas.append(deepcopy(_ARTIFACT_SCHEMA))
        names = {schema["function"]["name"] for schema in self._tool_schemas}
        for schema in extra_tool_schemas or []:
            name = schema.get("function", {}).get("name")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("额外工具 schema 名称非法或重名")
            names.add(name)
            self._tool_schemas.append(deepcopy(schema))
        for name, handler in (extra_tool_handlers or {}).items():
            if name == "read_artifact_slice" or name in self._tool_handlers or not isinstance(name, str) or not name or not callable(handler):
                raise ValueError("额外工具 handler 名称非法、重名或不可调用")
            self._tool_handlers[name] = handler
        loader = SkillLoader(skills_dir if skills_dir is not None else self._workspace / "skills")
        self._skill_catalog = loader.get_catalog_prompt()
        self._system_prompt = LayeredSystemPrompt(
            DEFAULT_L1_IMMUTABLE_BOUNDARY, self._skill_catalog
        ).render()
        self._run_lock = asyncio.Lock()

    async def arun(
        self, user_prompt: str, *, session_id: str | None = None,
        mode: Literal["FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"] = "FAULT_DIAGNOSIS",
        pg_dsn: str | None = None,
        token_budget: TokenBudget | int | None = None,
        goal_condition: str | None = None,
        event_callback: EventCallback | None = None,
    ) -> MvpRunResult:
        """运行最小图；所有终态先落本地快照，可选压缩与 PG 失败亦保留现场。"""
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt 必须为非空文本")
        if mode not in {"FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"}:
            raise ValueError("未知诊断模式")
        async with self._run_lock:
            started = perf_counter()
            self._breaker.reset()
            recorder = TraceRecorder(session_id or uuid4().hex, self._transcripts_dir)
            budget = TokenBudget(token_budget) if isinstance(token_budget, int) else token_budget
            starting_prompt = budget.prompt_tokens if budget else 0
            starting_completion = budget.completion_tokens if budget else 0
            handlers = dict(self._tool_handlers)
            private_dirs: tuple[Path, ...] = ()
            if self._compactor is not None:
                compactor = self._compactor
                private_dirs = compactor.protected_dirs

                async def read_artifact(args: dict[str, Any]) -> str:
                    """绑定服务端会话，始终通过标准工具执行器与 HookBus。"""
                    return await compactor.read_slice_for_tool(recorder.session_id, args)

                handlers["read_artifact_slice"] = read_artifact
            callback = event_callback if event_callback is not None else self._event_callback
            events: list[dict[str, Any]] = []
            pending_notices: list[BackgroundTaskNotice] = []
            if self._goal_controller is not None:
                self._goal_controller.reset()
            state: CodeSentinelState = {
                "session_id": recorder.session_id, "mode": mode,
                "messages": [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "turn_index": 1, "max_turns": self._max_turns, "prompt_tokens": 0,
                "completion_tokens": 0, "status": "RUNNING", "final_answer": "", "last_error": "",
            }
            latest = state
            if goal_condition is not None:
                state["goal_condition"] = goal_condition

            def record_span(*args: Any, **kwargs: Any) -> TraceSpan:
                """先持久化再排队事件，不从同步记录点创建悬空异步回调。"""
                span = recorder.record_span(*args, **kwargs)
                events.append({"event_type": "span", **span.to_dict()})
                return span

            async def flush_events() -> None:
                """主图单线程等待回调；回调异常留痕且不改变诊断结果。"""
                batch = list(events)
                events.clear()
                if callback is None:
                    return
                for event in batch:
                    try:
                        result = callback(deepcopy(event))
                        if inspect.isawaitable(result):
                            await result
                    except Exception as error:
                        recorder.record_span(latest["turn_index"], "EXIT", "event_callback.error", duration_ms=0, is_error=True,
                                             detail={"event": event, "error_type": type(error).__name__, "error": str(error)})

            def observed(node: Callable[[CodeSentinelState], Awaitable[CodeSentinelState]]) -> Callable[[CodeSentinelState], Awaitable[CodeSentinelState]]:
                """在节点边界实时排空 Span 事件，禁止等图结束后才重放。"""
                async def invoke(current: CodeSentinelState) -> CodeSentinelState:
                    stages = {"worker_llm_node": "WORKER_LLM", "hooked_tool_node": "HOOK_TOOL",
                              "goal_evaluator_node": "GOAL_JUDGE", "exit_node": "EXIT", "inject_and_compact_node": "COMPACT"}
                    fallback = "RAG" if "rag" in node.__name__ or "rewrite" in node.__name__ else "INTAKE"
                    stage = stages.get(node.__name__, fallback)
                    events.append({"event_type": "node", "session_id": recorder.session_id, "stage": stage, "action_name": node.__name__, "turn_index": current["turn_index"], "detail": {"transition": "enter"}})
                    await flush_events()
                    try:
                        return await node(current)
                    finally:
                        await flush_events()
                return invoke
            rag_enabled, rag_reason = False, "no_pipeline"
            if self._rag_pipeline is not None:
                gate_start = perf_counter()
                rag_enabled, rag_reason = (
                    should_trigger_rag(user_prompt, mode) if self._enable_rag_intent_gate else (True, "gate_disabled")
                )
                gate_ms = int((perf_counter() - gate_start) * 1000)
            if rag_enabled:
                state.update(rag_query=user_prompt, rag_retries=0, rag_top_score=0.0, rag_context="", rag_hits=[])
            any_compacted = False

            def remember(current: CodeSentinelState, **updates: Any) -> CodeSentinelState:
                """每个节点保存完整最新状态，图引擎异常时仍有可还原现场。"""
                nonlocal latest
                latest = cast(CodeSentinelState, {**current, **updates})
                return latest

            def snapshot(current: CodeSentinelState) -> Path:
                """保存当前消息、版本与累计指标；原文保留在工具 Span 和压缩归档中。"""
                return recorder.save_transcript_snapshot(
                    status=current["status"], messages=current["messages"],
                    final_answer=current["final_answer"], error=current["last_error"],
                    meta={
                        "prompt_tokens": current["prompt_tokens"],
                        **({"budget_limit": budget.limit, "budget_used": budget.used,
                            "unknown_reserved": budget.unknown} if budget else {}),
                        "completion_tokens": current["completion_tokens"],
                        "turn_index": current["turn_index"], "max_turns": current["max_turns"],
                        "circuit_open_count": self._breaker.open_count,
                        "version": "v1.0" if self._goal_controller is not None or self._background_manager is not None else "v0.5" if self._m4_enabled else "v0.3" if self._compactor is not None else "v0.1",
                        "context_compacted": any_compacted,
                        **({"stop_decision": current.get("stop_decision"), "goal_reason": current.get("goal_reason"),
                            "consecutive_blocks": current.get("consecutive_blocks", 0), "background_notices_injected": current.get("background_notices_injected", 0)}
                           if self._goal_controller is not None or self._background_manager is not None else {}),
                        **({"rag_retries": current.get("rag_retries", 0), "rag_top_score": current.get("rag_top_score", 0),
                            "rag_trace_path": str(self._rag_pipeline.recorder.transcript_path)} if rag_enabled and self._rag_pipeline is not None else {}),
                    },
                )

            async def rewrite_rag(current: CodeSentinelState, attempt: int, action: str) -> CodeSentinelState:
                """有界改写节点共享实现，原始目标始终取 user_prompt，不递归扩展旧改写。"""
                remember(current)
                started_at = perf_counter()
                assert self._rag_pipeline is not None
                try:
                    query = await self._rag_pipeline.rewrite_query(user_prompt, attempt=attempt)
                    usage = self._rag_pipeline.last_rewrite_usage
                    record_span(0, "RAG", action, duration_ms=int((perf_counter() - started_at) * 1000),
                                          token_delta=usage["total_tokens"], detail={"query": query, "attempt": attempt,
                                          "pipeline_trace_path": str(self._rag_pipeline.recorder.transcript_path)})
                    return remember(current, rag_query=query, rag_retries=attempt,
                                    prompt_tokens=current["prompt_tokens"] + usage["prompt_tokens"],
                                    completion_tokens=current["completion_tokens"] + usage["completion_tokens"])
                except Exception as error:
                    record_span(0, "RAG", action, duration_ms=int((perf_counter() - started_at) * 1000), is_error=True,
                                          detail={"original_query": user_prompt, "attempt": attempt,
                                                  "error_type": type(error).__name__, "error": str(error)})
                    raise

            async def intake_rewrite_node(current: CodeSentinelState) -> CodeSentinelState:
                """RAG 首检改写入口；不改变原始用户消息和不可变系统红线。"""
                return await rewrite_rag(current, 0, "intake_rewrite_node")

            async def rag_rewrite_retry_node(current: CodeSentinelState) -> CodeSentinelState:
                """低置信条件边唯一回路，最多一次改写重检。"""
                return await rewrite_rag(current, current.get("rag_retries", 0) + 1, "rag_rewrite_retry_node")

            async def hybrid_rag_node(current: CodeSentinelState) -> CodeSentinelState:
                """双路召回与精排结果完整写 Span，状态保存可序列化客观命中。"""
                remember(current)
                started_at = perf_counter()
                assert self._rag_pipeline is not None
                query = current.get("rag_query", user_prompt)
                try:
                    hits, score = await self._rag_pipeline.run_once(query, mode="hybrid")
                    low = not hits or score < self._rag_pipeline.corrective_threshold
                    record_span(0, "RAG", "hybrid_rag_node", duration_ms=int((perf_counter() - started_at) * 1000),
                                          detail={"query": query, "attempt": current.get("rag_retries", 0), "top_score": score,
                                                  "corrective_threshold": self._rag_pipeline.corrective_threshold,
                                                  "hit_doc_ids": [hit.chunk.doc_id for hit in hits],
                                                  "hit_error_signatures": [hit.chunk.error_signature for hit in hits],
                                                  "hits": [asdict(hit) for hit in hits]})
                    return remember(current, rag_top_score=score, rag_hits=[asdict(hit) for hit in hits],
                                    rag_context=self._rag_pipeline.format_context(hits, low_confidence=low))
                except Exception as error:
                    record_span(0, "RAG", "hybrid_rag_node", duration_ms=int((perf_counter() - started_at) * 1000), is_error=True,
                                          detail={"query": query, "error_type": type(error).__name__, "error": str(error)})
                    raise

            def corrective_rag_router(current: CodeSentinelState) -> Literal["rag_rewrite_retry_node", "rag_finalize_node"]:
                """低置信才走一次回路；不增加 Worker LLM 轮次，不引入 M5 裁判。"""
                assert self._rag_pipeline is not None
                route: Literal["rag_rewrite_retry_node", "rag_finalize_node"] = "rag_finalize_node"
                if current.get("rag_top_score", 0) < self._rag_pipeline.corrective_threshold and current.get("rag_retries", 0) < min(1, self._rag_pipeline.max_retries):
                    route = "rag_rewrite_retry_node"
                record_span(0, "RAG", "corrective_rag_router", duration_ms=0,
                                      detail={"route": route, "rag_retries": current.get("rag_retries", 0),
                                              "top_score": current.get("rag_top_score", 0),
                                              "corrective_threshold": self._rag_pipeline.corrective_threshold,
                                              "max_retries": min(1, self._rag_pipeline.max_retries)})
                return route

            async def rag_finalize_node(current: CodeSentinelState) -> CodeSentinelState:
                """仅追加 L2 历史知识区；L1 与原始技能目录前缀逐字节保持一致。"""
                messages = deepcopy(current["messages"])
                messages[0]["content"] = LayeredSystemPrompt(
                    DEFAULT_L1_IMMUTABLE_BOUNDARY, self._skill_catalog, current.get("rag_context", ""),
                ).render()
                if not messages[0]["content"].startswith(self._system_prompt):
                    raise ValueError("RAG 注入改变了原始 L1/L2 安全前缀")
                record_span(0, "RAG", "rag_finalize_node", duration_ms=0,
                                      detail={"rag_retries": current.get("rag_retries", 0), "retrieved_context": current.get("rag_context", "")})
                return remember(current, messages=messages)

            def record_compaction(
                current: CodeSentinelState, result: CompactionResult, action: str, started_at: float,
            ) -> None:
                """统一记录常规压缩和原地自愈，不把未发生的改动计作压缩成功。"""
                nonlocal any_compacted
                any_compacted = any_compacted or result.compacted
                record_span(
                    current["turn_index"], "COMPACT", action,
                    duration_ms=int((perf_counter() - started_at) * 1000),
                    detail={
                        "stages_applied": list(result.stages_applied),
                        "chars_before": result.chars_before, "chars_after": result.chars_after,
                        "messages_before": result.messages_before, "messages_after": result.messages_after,
                        "persisted_uris": list(result.persisted_uris), "archive_path": result.archive_path,
                    },
                )

            async def inject_and_compact_node(current: CodeSentinelState) -> CodeSentinelState:
                """严格依次回注后台通知、追加 Todo 提醒、执行 M3 压缩。"""
                remember(current)
                if self._background_manager is not None:
                    notices = [*pending_notices, *self._background_manager.drain_notifications()]
                    pending_notices.clear()
                    if notices:
                        message = format_notices_message(notices)
                        current = remember(current, messages=[*current["messages"], message],
                                           background_notices_injected=current.get("background_notices_injected", 0) + len(notices))
                        record_span(current["turn_index"], "INTAKE", "background.inject", duration_ms=0,
                                    is_error=any(notice.status != "completed" for notice in notices), detail={"message": message})
                if self._todo_manager is not None:
                    nudge = self._todo_manager.build_nudge_if_needed()
                    if nudge:
                        current = remember(current, messages=[*current["messages"], {"role": "user", "content": nudge}])
                        record_span(current["turn_index"], "INTAKE", "todo.nudge", duration_ms=0, detail={"nudge": nudge})
                if self._compactor is None:
                    return current
                compact_started = perf_counter()
                try:
                    result = await self._compactor.compact(current["messages"], session_id=current["session_id"])
                    if result.compacted:
                        record_compaction(current, result, "inject_and_compact_node", compact_started)
                        return remember(current, messages=result.messages)
                    return current
                except Exception as error:
                    record_span(
                        current["turn_index"], "COMPACT", "inject_and_compact_node",
                        duration_ms=int((perf_counter() - compact_started) * 1000), is_error=True,
                        detail={"messages": current["messages"], "error_type": type(error).__name__, "error": str(error)},
                    )
                    raise

            async def worker_llm_node(current: CodeSentinelState) -> CodeSentinelState:
                """调用真实兼容协议；可选压缩器单轮最多自愈一次，失败请求先完整留痕。"""
                remember(current)
                node_started = perf_counter()
                request = deepcopy(current["messages"])
                try:
                    reactive_attempts = 0
                    while True:
                        try:
                            result = await diagnostic_chat(
                                self._llm_client,
                                cast(list[ChatCompletionMessageParam], deepcopy(request)),
                                tools=cast(list[ChatCompletionToolParam], deepcopy(self._tool_schemas)),
                            )
                            break
                        except PromptTooLongError as error:
                            if self._compactor is None or reactive_attempts >= min(1, self._compactor.config.max_reactive_retries):
                                raise
                            record_span(
                                current["turn_index"], "WORKER_LLM", "worker_llm_node",
                                duration_ms=int((perf_counter() - node_started) * 1000), is_error=True,
                                detail={"request_messages": request, "error_type": "PROMPT_TOO_LONG",
                                        "error": str(error), "reactive_attempt": reactive_attempts + 1},
                            )
                            reactive_attempts += 1
                            compact_started = perf_counter()
                            try:
                                recovered = await self._compactor.reactive_compact(request, session_id=current["session_id"])
                            except Exception as compact_error:
                                record_span(
                                    current["turn_index"], "COMPACT", "reactive_compact",
                                    duration_ms=int((perf_counter() - compact_started) * 1000), is_error=True,
                                    detail={"request_messages": request, "error_type": type(compact_error).__name__,
                                            "error": str(compact_error)},
                                )
                                raise
                            record_compaction(current, recovered, "reactive_compact", compact_started)
                            request = recovered.messages
                            current = remember(current, messages=request)
                            node_started = perf_counter()
                    assistant = _prepare_assistant(result["assistant"])
                    prompt_tokens = result["usage"]["prompt_tokens"]
                    completion_tokens = result["usage"]["completion_tokens"]
                    calls = assistant.get("tool_calls", [])
                    status = ("RUNNING" if current["turn_index"] < current["max_turns"] else "MAX_TURNS") if calls else "COMPLETED"
                    if not calls and self._goal_controller is not None:
                        status = "RUNNING"
                    if self._todo_manager is not None:
                        self._todo_manager.tick_turn()
                    updated = remember(
                        current, messages=[*current["messages"], assistant], status=status,
                        prompt_tokens=current["prompt_tokens"] + prompt_tokens,
                        completion_tokens=current["completion_tokens"] + completion_tokens,
                        final_answer=(assistant.get("content") or "") if not calls else current["final_answer"],
                    )
                    record_span(
                        current["turn_index"], "WORKER_LLM", "worker_llm_node",
                        duration_ms=int((perf_counter() - node_started) * 1000),
                        token_delta=prompt_tokens + completion_tokens,
                        detail={"request_messages": request, "response": result},
                    )
                    return updated
                except Exception as error:
                    label = "PROMPT_TOO_LONG" if isinstance(error, PromptTooLongError) else type(error).__name__
                    updated = remember(current, status="ERROR", last_error=label)
                    record_span(
                        current["turn_index"], "WORKER_LLM", "worker_llm_node",
                        duration_ms=int((perf_counter() - node_started) * 1000), is_error=True,
                        detail={"request_messages": request, "error_type": label, "error": str(error)},
                    )
                    if isinstance(error, BudgetExceededError):
                        raise
                    return updated

            async def hooked_tool_node(current: CodeSentinelState) -> CodeSentinelState:
                """逐条回填并立即留痕；后续调用取消/异常不得丢失已完成结果。"""
                updated = remember(current)
                node_started = perf_counter()
                calls = current["messages"][-1]["tool_calls"]
                has_error = False
                for call in calls:
                    message, envelope = await execute_tool_call_with_envelope(
                        call, handlers, self._hook_bus,
                        {"session_id": current["session_id"], "turn_index": current["turn_index"]},
                    )
                    updated = remember(updated, messages=[*updated["messages"], message])
                    has_error = has_error or not envelope.ok
                    record_span(
                        current["turn_index"], "HOOK_TOOL", call["function"]["name"],
                        duration_ms=int(envelope.meta["duration_ms"]), is_error=not envelope.ok,
                        detail={"tool_call": call, "tool_message": message, "code": envelope.code},
                    )
                    await flush_events()
                record_span(
                    current["turn_index"], "HOOK_TOOL", "hooked_tool_node",
                    duration_ms=int((perf_counter() - node_started) * 1000),
                    is_error=has_error,
                    detail={"tool_results": len(calls)},
                )
                return remember(updated, turn_index=current["turn_index"] + 1)

            async def exit_node(current: CodeSentinelState) -> CodeSentinelState:
                """触发 Stop 并保留完整现场；轮次封顶时未执行调用也逐一配对返回错误信封。"""
                messages = list(current["messages"])
                if current["status"] == "MAX_TURNS":
                    for call in messages[-1].get("tool_calls", []):
                        envelope = ToolEnvelope.failure(
                            "EXEC_ERROR", "达到 MAX_TURNS，此调用未执行。",
                            retry_hint="保留现场后调整调查计划或显式提高轮次上限。",
                            meta={"duration_ms": 0, "executed": False, "stop_reason": "MAX_TURNS"},
                        )
                        message = {"role": "tool", "tool_call_id": call["id"], "content": envelope.to_json()}
                        messages.append(message)
                        record_span(
                            current["turn_index"], "HOOK_TOOL", call["function"]["name"],
                            duration_ms=0, is_error=True,
                            detail={"tool_call": call, "tool_message": message, "code": envelope.code},
                        )
                if budget is not None:
                    current = remember(current, prompt_tokens=budget.prompt_tokens - starting_prompt,
                                       completion_tokens=budget.completion_tokens - starting_completion)
                updated = remember(current, messages=messages)
                stop_outputs = await self._hook_bus.emit("Stop", state=deepcopy(updated), context={"session_id": recorder.session_id})
                record_span(
                    updated["turn_index"], "EXIT", "exit_node", duration_ms=0,
                    is_error=updated["status"] not in {"COMPLETED", "ACHIEVED"},
                    detail={"status": updated["status"], "last_error": updated["last_error"],
                            "stop_hook_outputs": stop_outputs},
                )
                snapshot(updated)
                return updated

            async def goal_evaluator_node(current: CodeSentinelState) -> CodeSentinelState:
                """独立裁判终审；在途或待回注结果优先 DEFER，裁决全部留痕。"""
                remember(current)
                assert self._goal_controller is not None
                started_at = perf_counter()
                background_running = bool(self._background_manager is not None and (
                    self._background_manager.has_running() or self._background_manager.has_pending_notifications() or pending_notices
                ))
                has_incomplete_todos = self._todo_manager is not None and self._todo_manager.has_incomplete()
                controller = self._goal_controller

                def judge_detail() -> dict[str, Any]:
                    """短路、正常裁决与异常使用同一组审计字段。"""
                    return {
                        "adaptive_fast_pass": controller.adaptive_fast_pass,
                        "evidence_delta_count": controller.evidence_delta_count,
                        "judge_profile": controller.judge_profile,
                        "no_delta_blocks": controller.no_delta_blocks,
                        "consecutive_blocks": controller.consecutive_blocks,
                        "has_incomplete_todos": has_incomplete_todos,
                        "background_running": background_running,
                        "judge_trace": controller.last_trace,
                    }

                try:
                    decision, evaluation, usage = await controller.decide(
                        messages=current["messages"], final_answer=current["final_answer"],
                        background_running=background_running,
                        goal_condition=current.get("goal_condition") or f"{controller.default_goal_condition}\n用户任务：{user_prompt}",
                        mode=current["mode"], has_incomplete_todos=has_incomplete_todos,
                    )
                    action_name = "adaptive_fast_pass" if controller.adaptive_fast_pass else "goal_evaluator_node"
                    record_span(current["turn_index"], "GOAL_JUDGE", action_name, duration_ms=int((perf_counter() - started_at) * 1000),
                                token_delta=usage.get("total_tokens", 0), is_error=decision.action in {"block", "failed", "limit"},
                                detail={**judge_detail(), "action": decision.action, "reason": decision.reason,
                                        "evaluation": asdict(evaluation) if evaluation is not None else None})
                    updates: dict[str, Any] = {
                        "stop_decision": decision.action, "goal_reason": decision.reason,
                        "consecutive_blocks": controller.consecutive_blocks,
                        "prompt_tokens": current["prompt_tokens"] + usage.get("prompt_tokens", 0),
                        "completion_tokens": current["completion_tokens"] + usage.get("completion_tokens", 0),
                    }
                    if decision.action == "block":
                        if current["turn_index"] >= current["max_turns"]:
                            updates["status"] = "MAX_TURNS"
                        else:
                            # 仅为已获准的最后一次补调留一轮总结机会，每会话至多延长一轮。
                            if current["turn_index"] + 1 == self._max_turns:
                                updates["max_turns"] = self._max_turns + 1
                            updates.update(turn_index=current["turn_index"] + 1, messages=[*current["messages"], {
                                "role": "user", "content": (
                                    f"[独立裁判 BLOCK] {decision.reason}\n仅补调本项授权只读证据，已拦截或熔断则停止重试。"
                                    "保留原任务全部结论，逐文件用完整相对路径:行号或探针名及字段简短引用，不扩展任务。"
                                ),
                            }])
                    elif decision.action in {"achieved", "failed", "limit"}:
                        updates["status"] = {"achieved": "ACHIEVED", "failed": "FAILED", "limit": "LIMIT_HALTED"}[decision.action]
                    return remember(current, **updates)
                except Exception as error:
                    record_span(current["turn_index"], "GOAL_JUDGE", "goal_evaluator_node", duration_ms=int((perf_counter() - started_at) * 1000), is_error=True,
                                detail={**judge_detail(), "error_type": type(error).__name__, "error": str(error)})
                    raise

            async def await_background_node(current: CodeSentinelState) -> CodeSentinelState:
                """等待结果后暂存通知，严格留到下一安全点修改 messages。"""
                assert self._background_manager is not None
                started_at = perf_counter()
                # 整个节点只允许一个总等待窗口；部分通知到达可正常回注继续。
                timed_out = False
                try:
                    async with asyncio.timeout(self._background_wait_timeout):
                        while not pending_notices and self._background_manager.has_running():
                            pending_notices.extend(await self._background_manager.wait_next())
                        pending_notices.extend(self._background_manager.drain_notifications())
                except TimeoutError:
                    timed_out = True
                if timed_out:
                    reason = "BACKGROUND_WAIT_TIMEOUT: 后台探针等待超过总时限"
                    record_span(current["turn_index"], "INTAKE", "await_background_node", duration_ms=int((perf_counter() - started_at) * 1000),
                                is_error=True, detail={"error_type": "BACKGROUND_WAIT_TIMEOUT", "timeout_seconds": self._background_wait_timeout,
                                                       "running_labels": self._background_manager.running_labels()})
                    return remember(current, status="FAILED", last_error=reason, stop_decision="failed", goal_reason=reason)
                record_span(current["turn_index"], "INTAKE", "await_background_node", duration_ms=int((perf_counter() - started_at) * 1000),
                            detail={"notices_ready": len(pending_notices)})
                return remember(current)

            def route_after_goal(current: CodeSentinelState) -> str:
                """五态路由；只有 BLOCK 与 DEFER 回到主循环。"""
                if current["status"] != "RUNNING":
                    return "exit_node"
                return "await_background_node" if current.get("stop_decision") == "defer" else entry

            def route_after_worker(current: CodeSentinelState) -> Literal["hooked_tool_node", "goal_evaluator_node", "exit_node"]:
                """默认保持旧版自然停止；挂载裁判才进入终审。"""
                if current["status"] != "RUNNING":
                    return "exit_node"
                if current["messages"][-1].get("tool_calls"):
                    return "hooked_tool_node"
                return "goal_evaluator_node" if self._goal_controller is not None else "exit_node"

            builder = StateGraph(CodeSentinelState)
            builder.add_node("worker_llm_node", observed(worker_llm_node))
            builder.add_node("hooked_tool_node", observed(hooked_tool_node))
            builder.add_node("exit_node", observed(exit_node))
            entry = "worker_llm_node"
            if self._compactor is not None or self._background_manager is not None or self._todo_manager is not None:
                entry = "inject_and_compact_node"
                builder.add_node(entry, observed(inject_and_compact_node))
                builder.add_edge(entry, "worker_llm_node")
            if self._goal_controller is not None:
                builder.add_node("goal_evaluator_node", observed(goal_evaluator_node))
                builder.add_conditional_edges("goal_evaluator_node", route_after_goal,
                                              path_map={name: name for name in {"exit_node", entry, "await_background_node"}})
                builder.add_node("await_background_node", observed(await_background_node))
                builder.add_conditional_edges("await_background_node", lambda current: entry if current["status"] == "RUNNING" else "exit_node",
                                              path_map={entry: entry, "exit_node": "exit_node"})
            if self._rag_pipeline is not None:
                builder.add_node("intake_rewrite_node", observed(intake_rewrite_node))
                builder.add_node("hybrid_rag_node", observed(hybrid_rag_node))
                builder.add_node("rag_rewrite_retry_node", observed(rag_rewrite_retry_node))
                builder.add_node("rag_finalize_node", observed(rag_finalize_node))
                def rag_gate(current: CodeSentinelState) -> str:
                    """仅故障及历史知识请求走前置检索，跳过时仍保留安全点和主动 KB 工具。"""
                    route = "intake_rewrite_node" if rag_enabled else entry
                    record_span(0, "RAG", "rag_intent_gate", duration_ms=gate_ms,
                                detail={"enabled": self._enable_rag_intent_gate, "triggered": rag_enabled,
                                        "reason": rag_reason, "mode": mode, "route": route})
                    record_span(0, "INTAKE", "rag_gate", duration_ms=0,
                                detail={"route": route, "matched": rag_reason.partition(":")[2] or None})
                    return route

                builder.add_conditional_edges(START, rag_gate, path_map={entry: entry, "intake_rewrite_node": "intake_rewrite_node"})
                builder.add_edge("intake_rewrite_node", "hybrid_rag_node")
                builder.add_conditional_edges("hybrid_rag_node", corrective_rag_router)
                builder.add_edge("rag_rewrite_retry_node", "hybrid_rag_node")
                builder.add_edge("rag_finalize_node", entry)
            else:
                builder.add_edge(START, entry)
            worker_routes = {name: name for name in ("hooked_tool_node", "exit_node")}
            if self._goal_controller is not None:
                worker_routes["goal_evaluator_node"] = "goal_evaluator_node"
            builder.add_conditional_edges("worker_llm_node", route_after_worker, path_map=worker_routes)
            builder.add_edge("hooked_tool_node", entry)
            builder.add_edge("exit_node", END)
            compiled = builder.compile()
            try:
                submit = await self._hook_bus.emit("UserPromptSubmit", prompt=user_prompt, context={"session_id": recorder.session_id})
                record_span(0, "INTAKE", "intake", duration_ms=0, detail={
                    "messages": state["messages"], "hook_outputs": submit, "mode": mode,
                })
                recursion_limit = self._max_turns * 4 + 10 if self._compactor is not None else self._max_turns * 3 + 5
                if self._rag_pipeline is not None:
                    recursion_limit += 10
                if self._goal_controller is not None:
                    recursion_limit += self._max_turns * 8 + 20
                with diagnostic_budget(budget), protect_runtime_dirs(private_dirs):
                    state = await compiled.ainvoke(state, config={"recursion_limit": recursion_limit})
            except BudgetExceededError as error:
                state = remember(latest, status="BUDGET_EXCEEDED", last_error=str(error))
                record_span(state["turn_index"], "EXIT", "budget.exceeded", duration_ms=0, is_error=True,
                            detail={"error": str(error), "used": budget.used if budget else None})
                state = await exit_node(state)
            except BaseException as error:
                state = remember(latest, status="ERROR", last_error=type(error).__name__)
                record_span(
                    state["turn_index"], "EXIT", "graph.exception", duration_ms=0, is_error=True,
                    detail={"error_type": type(error).__name__, "error": str(error)},
                )
                snapshot(state)
                if not isinstance(error, Exception):
                    raise
            finally:
                if self._background_manager is not None:
                    await self._background_manager.cancel_all()
                    notices = [*pending_notices, *self._background_manager.drain_notifications()]
                    if notices:
                        record_span(latest["turn_index"], "EXIT", "background.cleanup", duration_ms=0,
                                    is_error=any(notice.status != "completed" for notice in notices),
                                    detail={"message": format_notices_message(notices)})
                        snapshot(latest)
                await flush_events()

            flushed = 0
            if pg_dsn is not None:
                try:
                    flushed = await recorder.flush_to_postgres(pg_dsn, session=state,
                                                               latency_ms=int((perf_counter() - started) * 1000))
                except Exception as error:
                    state = remember(state, status="ERROR", last_error=f"TRACE_PG_FLUSH_ERROR: {type(error).__name__}")
                    snapshot(state)
            return MvpRunResult(
                deepcopy(state), recorder.spans, recorder.transcript_path,
                self._breaker.open_count, (perf_counter() - started) * 1000, flushed,
            )


CodeSentinelGraph = MvpDiagnosticGraph
