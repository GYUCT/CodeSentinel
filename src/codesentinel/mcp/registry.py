"""MCP 命名空间桥接与原生 MCP Server；图和 MCP 请求统一经过安全执行器。"""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Literal
from uuid import uuid4
from weakref import WeakKeyDictionary

from codesentinel.graph.mvp_tools import build_mvp_tool_bundle
from codesentinel.harness.circuit_breaker import ToolCircuitBreaker
from codesentinel.harness.hooks import HookBus, ToolHandler
from codesentinel.harness.protocol import ToolEnvelope, execute_tool_call_with_envelope
from codesentinel.harness.security import make_path_sandbox_hook, make_readonly_sql_hook, make_shell_security_hook
from codesentinel.harness.trace import TraceRecorder
from codesentinel.mcp.backend_diag import explain_sql, inspect_pg_indexes, inspect_redis_stream, search_code_symbol
from codesentinel.rag.retriever import CorrectiveRagPipeline

_KB_TOOL = "mcp__backend_diag__search_knowledge_base"


def build_backend_diag_hook_bus(workspace_root: Path) -> HookBus:
    """M4 仅对固定 KB 工具的自然语言 query 区分语义；其他守卫原样保留。"""
    bus = HookBus()
    sql_guard = make_readonly_sql_hook()

    def sql_hook(tool_name: str, tool_args: dict[str, Any], tool_call_id: str, context: dict[str, Any] | None = None) -> str | None:
        """KB query 只传给知识检索，不执行 SQL；仍校验其他 sql 字段和全部外部钩子。"""
        checked = {key: value for key, value in tool_args.items() if key != "query"} if tool_name == _KB_TOOL else tool_args
        return sql_guard(tool_name=tool_name, tool_args=checked, tool_call_id=tool_call_id, context=context)

    bus.register("PreToolUse", make_shell_security_hook(), name="shell_security")
    bus.register("PreToolUse", sql_hook, name="readonly_sql")
    bus.register("PreToolUse", make_path_sandbox_hook(workspace_root), name="path_sandbox")
    return bus


@dataclass(frozen=True)
class McpToolSpec:
    """注册一个具名、有限粒度的只读工具，不暴露通用 Shell。"""

    server_name: str
    tool_name: str
    tier: Literal["high_atomic", "mid_symbol", "low_fallback"]
    description: str
    parameters_schema: dict[str, Any]
    handler: ToolHandler


@dataclass(frozen=True)
class _McpSessionState:
    """独立会话的安全总线、连续失败计数与审计轨迹；不持有客户端引用。"""

    bus: HookBus
    breaker: ToolCircuitBreaker
    recorder: TraceRecorder


class McpToolRegistry:
    """注册、导出 OpenAI schemas，并可创建真正 MCP SDK Server。"""

    def __init__(self, workspace_root: Path | None = None, transcripts_dir: Path | None = None) -> None:
        """每实例独立安全钩子和熔断会话，审计记录保留完整工具请求及信封。"""
        self._specs: dict[str, McpToolSpec] = {}
        self._workspace = (workspace_root or Path.cwd()).resolve()
        self._transcripts_dir = transcripts_dir
        self._default_session = self._new_session_state()
        self._bus = self._default_session.bus
        self._breaker = self._default_session.breaker
        self.recorder = self._default_session.recorder
        self._sessions: WeakKeyDictionary[Any, _McpSessionState] = WeakKeyDictionary()

    def _new_session_state(self) -> _McpSessionState:
        """为每个客户端构造相同安全守卫及独立熔断器，不共享失败计数或文件。"""
        bus = build_backend_diag_hook_bus(self._workspace)
        breaker = ToolCircuitBreaker()
        breaker.attach_to(bus)
        return _McpSessionState(bus, breaker, TraceRecorder("mcp_" + uuid4().hex, self._transcripts_dir))

    def _session_for(self, ctx: Any) -> _McpSessionState:
        """优先绑定客户端连接；旧 SDK 或无会话上下文回退到默认会话。"""
        session = getattr(ctx, "session", None)
        if session is None:
            return self._default_session
        # 新 SDK 的 ServerSession 为每请求代理，底层 Connection 才是稳定的客户端键。
        # 旧版 ctx.session 自身稳定时直接作为弱引用键，值不得反向持有连接。
        key = getattr(session, "_connection", session)
        try:
            state = self._sessions.get(key)
        except TypeError:
            return self._default_session
        if state is None:
            state = self._new_session_state()
            self._sessions[key] = state
        return state

    def register(self, spec: McpToolSpec) -> str:
        """校验命名空间、粒度及重复名；复制 schema，拒绝 bash/shell 等万能入口。"""
        if any(not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name) is None for name in (spec.server_name, spec.tool_name)):
            raise ValueError("MCP server/tool 名称非法")
        name = f"mcp__{spec.server_name}__{spec.tool_name}"
        if len(name) > 64 or name in self._specs:
            raise ValueError("MCP 名称过长或重名")
        if spec.tier not in {"high_atomic", "mid_symbol", "low_fallback"} or not callable(spec.handler):
            raise ValueError("MCP 粒度或 handler 非法")
        if any(part in {"bash", "shell", "exec", "command"} for part in spec.tool_name.split("_")):
            raise ValueError("禁止注册万能 Shell 工具")
        if spec.parameters_schema.get("type") != "object":
            raise ValueError("MCP 参数 schema 必须为 object")
        self._specs[name] = McpToolSpec(spec.server_name, spec.tool_name, spec.tier, spec.description,
                                       deepcopy(spec.parameters_schema), spec.handler)
        return name

    def get_openai_tool_schemas(self) -> list[dict[str, Any]]:
        """返回可直接交给 M0 ChatClient 的独立 schema 副本。"""
        return [{"type": "function", "function": {"name": name, "description": spec.description,
                                                   "parameters": deepcopy(spec.parameters_schema)}} for name, spec in self._specs.items()]

    def get_handlers(self) -> dict[str, ToolHandler]:
        """返回处理器映射副本；调用方须经 HookBus 执行器，图已强制统一接入。"""
        return {name: spec.handler for name, spec in self._specs.items()}

    async def execute(self, name: str, arguments: Mapping[str, Any], *, tool_call_id: str | None = None) -> ToolEnvelope:
        """MCP 入口统一安全执行、同 ID 结果和完整失败留痕，不直接裸调 handler。"""
        return await self._execute_in_session(name, arguments, self._default_session, tool_call_id=tool_call_id)

    async def _execute_in_session(
        self, name: str, arguments: Mapping[str, Any], state: _McpSessionState, *, tool_call_id: str | None = None,
    ) -> ToolEnvelope:
        """共用执行路径只接收选定会话，不在并发请求间改写注册表默认状态。"""
        call = {"id": tool_call_id or uuid4().hex, "type": "function",
                "function": {"name": name, "arguments": json.dumps(dict(arguments), ensure_ascii=False)}}
        message, envelope = await execute_tool_call_with_envelope(call, self.get_handlers(), state.bus,
                                                                  {"session_id": state.recorder.session_id})
        state.recorder.record_span(0, "HOOK_TOOL", name, duration_ms=int(envelope.meta["duration_ms"]), is_error=not envelope.ok,
                                   detail={"tool_call": call, "tool_message": message, "code": envelope.code})
        return envelope

    def create_mcp_server(self) -> Any:
        """使用已安装 MCP SDK 暴露 list_tools/call_tool；传输层可由客户端选择。"""
        from mcp.server import Server
        from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

        async def list_tools(ctx: Any, params: Any) -> Any:
            """向 MCP 客户端发布受控的三层工具 schema。"""
            return ListToolsResult(tools=[Tool(name=name, description=spec.description, inputSchema=deepcopy(spec.parameters_schema))
                                          for name, spec in self._specs.items()])

        async def call_tool(ctx: Any, params: Any) -> Any:
            """真实 MCP 请求走同一执行器，回传结构化 ToolEnvelope JSON。"""
            envelope = await self._execute_in_session(params.name, params.arguments or {}, self._session_for(ctx))
            return CallToolResult(content=[TextContent(type="text", text=envelope.to_json())], isError=not envelope.ok)

        if hasattr(Server, "add_request_handler"):
            return Server("backend_diag", on_list_tools=list_tools, on_call_tool=call_tool)
        # 兼容 M0 未锁版本依赖可能安装的旧 SDK；所有协议分支仍走同一安全执行器。
        server = Server("backend_diag")

        @server.list_tools()
        async def legacy_list_tools() -> list[Tool]:
            """旧 SDK 的装饰器接口只返回工具列表。"""
            return (await list_tools(None, None)).tools

        @server.call_tool()
        async def legacy_call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
            """旧 SDK 工具调用同样保留信封、熔断与原始轨迹。"""
            envelope = await self.execute(name, arguments)
            return [TextContent(type="text", text=envelope.to_json())]

        return server


def build_backend_diag_registry(
    *, workspace_root: Path, pg_dsn: str | None = None, redis_url: str | None = None,
    rag_pipeline: CorrectiveRagPipeline | None = None, transcripts_dir: Path | None = None,
) -> McpToolRegistry:
    """绑定工作区及服务配置；缺配置时真实报错，不返回伪造诊断数据。"""
    registry = McpToolRegistry(workspace_root, transcripts_dir)
    schemas, handlers = build_mvp_tool_bundle(workspace_root)
    for schema in schemas:
        function = schema["function"]
        name = function["name"]
        registry.register(McpToolSpec("backend_diag", name, "high_atomic" if name == "read_git_diff" else "low_fallback",
                                      function["description"], function["parameters"], handlers[name]))

    async def plan(args: dict[str, Any]) -> str:
        """连接配置固定在服务端，模型参数无法覆盖 DSN。"""
        return await explain_sql(pg_dsn=pg_dsn or "", **args)

    async def indexes(args: dict[str, Any]) -> str:
        """查询真实 PG 索引和统计。"""
        return await inspect_pg_indexes(pg_dsn=pg_dsn or "", **args)

    async def stream(args: dict[str, Any]) -> str:
        """执行真实 Redis Stream 只读诊断。"""
        return await inspect_redis_stream(redis_url=redis_url or "", **args)

    async def symbols(args: dict[str, Any]) -> str:
        """等待源码检索完成，不创建后台任务或并发修改消息。"""
        return await asyncio.to_thread(search_code_symbol, workspace_root=workspace_root, **args)

    async def knowledge(args: dict[str, Any]) -> str:
        """从实际知识存储查询并输出文档原文、来源和置信度的客观证据。"""
        if rag_pipeline is None:
            raise ValueError("CorrectiveRagPipeline 未配置，无法检索历史知识")
        result = await rag_pipeline.retrieve_with_correction(**args)
        # 请求回显放入 meta；成功信封的客观 data 不回显用户关键词，避免污染旧评分器。
        data = json.dumps({"rag_retries": result.rag_retries, "low_confidence": result.low_confidence,
                           "context": result.rendered_context,
                           "documents": [{"doc_id": hit.chunk.doc_id, "error_signature": hit.chunk.error_signature,
                                          "content": hit.chunk.content, "metadata": hit.chunk.metadata, "score": hit.rerank_score}
                                         for hit in result.hits] if not result.low_confidence else []}, ensure_ascii=False)
        return ToolEnvelope.success(data, meta={"original_query": result.original_query,
                                    "effective_query": result.effective_query,
                                    "retrieval_trace_path": str(rag_pipeline.recorder.transcript_path)}).to_json()

    definitions = [
        ("explain_sql", "high_atomic", "只读 PostgreSQL EXPLAIN JSON，禁止 ANALYZE。", {"sql": {"type": "string"}}, ["sql"], plan),
        ("inspect_pg_indexes", "high_atomic", "查询真实 PG 索引与扫描统计。", {"table_name": {"type": "string"}, "schema": {"type": "string", "default": "public"}}, ["table_name"], indexes),
        ("inspect_redis_stream", "high_atomic", "只读 Redis XLEN/XINFO/XPENDING 堆积诊断。", {"stream_key": {"type": "string"}, "group": {"type": "string"}}, ["stream_key"], stream),
        ("search_code_symbol", "mid_symbol", "定位真实源码符号/注解及精确行号。", {"symbol": {"type": "string"}, "path": {"type": "string", "default": "."}, "max_matches": {"type": "integer", "minimum": 1, "maximum": 1000}}, ["symbol"], symbols),
        ("search_knowledge_base", "mid_symbol", "只读检索历史知识库，返回文档原文和来源证据；不证明线上实时状态。", {"query": {"type": "string"}, "component_tag": {"type": "string"}}, ["query"], knowledge),
    ]
    for name, tier, description, properties, required, handler in definitions:
        registry.register(McpToolSpec("backend_diag", name, tier, description,
                                      {"type": "object", "properties": properties, "required": required, "additionalProperties": False}, handler))
    return registry
