"""FastAPI 诊断入口与实时节点 SSE；测试可注入离线图和审计执行器。"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
import inspect
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from codesentinel.config import get_settings
from codesentinel.db.redis_client import open_redis_client, token_budget_key
from codesentinel.graph.mvp_graph import CodeSentinelGraph, EventCallback, MvpRunResult
from codesentinel.harness.compactor import ContextCompactor
from codesentinel.harness.goal import GoalController, GoalEvaluator
from codesentinel.harness.todo import TodoManager
from codesentinel.harness.trace import TraceRecorder
from codesentinel.llm.client import DeepSeekChatClient
from codesentinel.llm.embedding import DualModeEmbeddingClient
from codesentinel.mcp.registry import build_backend_diag_registry
from codesentinel.rag.chunker import load_knowledge_directory
from codesentinel.rag.reranker import HybridReranker
from codesentinel.rag.retriever import CorrectiveRagPipeline, InMemoryHybridStore, PostgresHybridStore
from codesentinel.runtime.background import BackgroundTaskManager
from codesentinel.runtime.workflow import StepExecutor, TokenBudget, WorkflowPartialFailureError, _safe_name, run_pr_audit_workflow


class DiagnoseRequest(BaseModel):
    """一次有界诊断请求，不允许用 session_id 操作归档目录。"""

    prompt: str = Field(min_length=1)
    mode: Literal["FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"] = "FAULT_DIAGNOSIS"
    session_id: str | None = None
    token_budget: int | None = Field(default=None, gt=0, strict=True)
    goal_condition: str | None = None

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        """与 Journal/Trace 共用严格文件名边界，拒绝路径和设备名。"""
        if value is not None:
            _safe_name(value)
        return value

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        """空白输入直接作为请求错误返回。"""
        if not value.strip():
            raise ValueError("prompt 不能为空白")
        return value


class PrAuditRequest(BaseModel):
    """同 run_id 与相同差异可直接复用已落盘审计结果。"""

    run_id: str
    diff_text: str = Field(min_length=1)
    token_budget: int = Field(default=50_000, gt=0)

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, value: str) -> str:
        """拒绝跨目录 Journal 写入。"""
        _safe_name(value)
        return value


GraphFactory = Callable[[], CodeSentinelGraph | Awaitable[CodeSentinelGraph]]


def _response(result: MvpRunResult) -> dict[str, Any]:
    return {"session_id": result.state["session_id"], "status": result.status, "final_answer": result.final_answer,
            "prompt_tokens": result.state["prompt_tokens"], "completion_tokens": result.state["completion_tokens"],
            "duration_ms": result.duration_ms, "circuit_open_count": result.circuit_open_count, "transcript_path": str(result.transcript_path)}


def create_app(
    *, graph_factory: GraphFactory | None = None, transcripts_dir: Path | None = None,
    journals_dir: Path | None = None, pr_audit_executor: StepExecutor | None = None,
) -> FastAPI:
    """共享外部客户端及知识库，每次诊断独立创建有状态的图、检索管线和裁判。"""
    root = Path(__file__).resolve().parents[3]

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """只装配默认工厂，显式配置的外部服务初始化失败时保留异常。"""
        if graph_factory is not None:
            yield
            return
        settings = get_settings()
        pg = settings.pg_dsn.get_secret_value().strip()
        redis_url = settings.redis_url.get_secret_value().strip()
        if "192.168.x.x" in pg:
            pg = ""
        if "192.168.x.x" in redis_url:
            redis_url = ""
        async with AsyncExitStack() as stack:
            embedding = DualModeEmbeddingClient(settings)
            stack.push_async_callback(embedding.aclose)
            store = PostgresHybridStore(pg) if pg else InMemoryHybridStore()
            chunks = load_knowledge_directory(root / "knowledge_base")
            vectors = await embedding.embed_texts([f"{c.error_signature}\n{c.title}\n{c.content}" for c in chunks])
            await store.upsert_chunks(chunks, vectors)
            worker = DeepSeekChatClient(settings)
            stack.push_async_callback(worker.aclose)
            judge = DeepSeekChatClient(settings.model_copy(update={"llm_model": settings.llm_judge_model}))
            stack.push_async_callback(judge.aclose)
            redis = await stack.enter_async_context(open_redis_client(settings)) if redis_url else None

            def default_graph() -> CodeSentinelGraph:
                """按会话隔离追踪器、熔断器和改写用量，显式挂载 M4 全套工具。"""
                directory = transcript_directory()
                pipeline = CorrectiveRagPipeline(store, embedding, HybridReranker(settings), worker,
                                                 transcripts_dir=directory)
                registry = build_backend_diag_registry(
                    workspace_root=settings.target_repo_root, pg_dsn=pg or None, redis_url=redis_url or None,
                    rag_pipeline=pipeline, transcripts_dir=directory,
                )
                return CodeSentinelGraph(
                    worker, settings.target_repo_root, skills_dir=root / "skills", transcripts_dir=directory,
                    rag_pipeline=pipeline, extra_tool_schemas=registry.get_openai_tool_schemas(),
                    extra_tool_handlers=registry.get_handlers(),
                    compactor=ContextCompactor(task_outputs_dir=settings.runtime_dir / ".task_outputs",
                                               transcripts_dir=directory, llm_client=worker),
                    background_manager=BackgroundTaskManager(), todo_manager=TodoManager(),
                    goal_controller=GoalController(GoalEvaluator(judge), block_cap=2),
                )

            application.state.default_graph = default_graph
            application.state.pg_dsn = pg or None
            application.state.redis = redis
            try:
                yield
            finally:
                del application.state.default_graph
                del application.state.pg_dsn
                del application.state.redis

    app = FastAPI(title="CodeSentinel", version="v1.0", lifespan=lifespan)

    def transcript_directory() -> Path:
        """延迟读取归档目录，避免模块导入时读取配置或创建客户端。"""
        return transcripts_dir if transcripts_dir is not None else get_settings().runtime_dir / ".transcripts"

    async def execute(request: DiagnoseRequest, callback: EventCallback | None = None) -> MvpRunResult:
        """为单个请求绑定服务端预算和追踪写入配置，异常时保留原始图快照。"""
        identifier = request.session_id or uuid4().hex
        graph: CodeSentinelGraph | None = None
        options: dict[str, Any] = {}
        try:
            if graph_factory is not None:
                graph_value = graph_factory()
                graph = await graph_value if inspect.isawaitable(graph_value) else graph_value
                if request.token_budget is not None:
                    options["token_budget"] = request.token_budget
            else:
                cap = get_settings().session_token_budget
                limit = min(request.token_budget or cap, cap)
                redis = app.state.redis
                options["token_budget"] = TokenBudget(limit, redis_client=redis,
                                                      redis_key=token_budget_key(identifier) if redis is not None else None)
                options["pg_dsn"] = app.state.pg_dsn
                graph = app.state.default_graph()
            return await graph.arun(request.prompt, session_id=identifier, mode=request.mode,
                                    goal_condition=request.goal_condition, event_callback=callback, **options)
        except BaseException as error:
            recorder = TraceRecorder(identifier, transcript_directory())
            recorder.record_span(0, "EXIT", "api.diagnose.error", duration_ms=0, is_error=True,
                                 detail={"error_type": type(error).__name__, "error": str(error), "prompt": request.prompt})
            # 图自身已在异常/finally 保存完整快照，外层不能用单条 user 覆盖最新现场。
            if graph is None:
                recorder.save_transcript_snapshot(status="ERROR", messages=[{"role": "user", "content": request.prompt}], error=str(error))
            raise

    @app.get("/health")
    async def health() -> dict[str, str]:
        """返回静态健康状态，不触发外部服务调用。"""
        return {"status": "ok", "service": "codesentinel", "version": "v1.0"}

    @app.post("/api/v1/sessions/diagnose")
    async def diagnose(request: DiagnoseRequest) -> dict[str, Any]:
        """等待图终态并返回可追溯的归档路径。"""
        request = request.model_copy(update={"session_id": request.session_id or uuid4().hex})
        try:
            return _response(await execute(request))
        except Exception as error:
            raise HTTPException(500, detail={"session_id": request.session_id, "error": str(error), "error_type": type(error).__name__}) from error

    @app.post("/api/v1/sessions/diagnose/stream")
    async def diagnose_stream(request: DiagnoseRequest) -> StreamingResponse:
        """生产者执行图，消费者立即输出节点/Span 与唯一终态帧。"""
        request = request.model_copy(update={"session_id": request.session_id or uuid4().hex})
        async def stream() -> AsyncIterator[str]:
            """逐帧转发事件；消费者断开时等待生产任务取消清理。"""
            queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

            async def enqueue_event(event: dict[str, Any]) -> None:
                """主图节点回调只向 SSE 队列投递数据。"""
                await queue.put(("span", event))

            async def producer() -> None:
                """执行有界图，并在所有中间帧之后发布唯一终态。"""
                try:
                    result = await execute(request, enqueue_event)
                    payload = _response(result)
                    await queue.put(("error" if result.status in {"ERROR", "BUDGET_EXCEEDED"} else "completed", payload))
                except Exception as error:
                    await queue.put(("error", {"session_id": request.session_id, "error": str(error), "error_type": type(error).__name__}))

            task = asyncio.create_task(producer())
            try:
                while True:
                    kind, payload = await queue.get()
                    yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    if kind in {"completed", "error"}:
                        break
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/v1/sessions/{session_id}/trace")
    async def trace(session_id: str) -> dict[str, Any]:
        """读取全部 Span 与最新完整快照，拒绝路径穿越和越界链接。"""
        try:
            _safe_name(session_id)
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from error
        directory = transcript_directory().resolve()
        path = directory / f"{session_id}.jsonl"
        if not path.resolve().is_relative_to(directory):
            raise HTTPException(422, detail="Trace 路径越界")
        if not path.is_file():
            raise HTTPException(404, detail="Trace 不存在")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        snapshots = [record for record in records if record.get("record_type") == "transcript_snapshot"]
        return {"session_id": session_id, "spans": [record for record in records if record.get("record_type") == "span"],
                "transcript_snapshot": snapshots[-1] if snapshots else None}

    @app.post("/api/v1/workflows/pr-audit")
    async def pr_audit(request: PrAuditRequest) -> Any:
        """规范化归档路径以共享进程级 Journal/步骤锁；部分失败返回可续跑结果。"""
        directory = (journals_dir if journals_dir is not None else get_settings().runtime_dir / ".journals").resolve()
        try:
            return await run_pr_audit_workflow(request.diff_text, run_id=request.run_id, journal_dir=directory,
                                               token_budget=request.token_budget, step_executor=pr_audit_executor,
                                               redis_client=getattr(app.state, "redis", None))
        except WorkflowPartialFailureError as error:
            return JSONResponse(status_code=206, content={"run_id": error.run_id, "status": "FAILED", "journal_path": str(error.journal_path),
                                "results": error.succeeded, "failures": {label: {"error_type": type(failure).__name__, "error": str(failure)} for label, failure in error.failures.items()}})

    return app


app = create_app()
