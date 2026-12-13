"""独立消息栈的有限子循环；M1 不引入压缩、后台任务或图编排。"""

from collections.abc import Mapping, Sequence, Set as AbstractSet
from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Protocol, cast

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat

from codesentinel.harness.hooks import HookBus, ToolHandler, execute_tool_calls_with_hooks
from codesentinel.llm.client import ChatResult

SPAWN_TOOL_NAMES: frozenset[str] = frozenset({
    "spawn_subagent", "delegate_subagent", "run_subagent",
})
_logger = logging.getLogger(__name__)


class ChatClientProtocol(Protocol):
    """与 M0 DeepSeekChatClient 相同签名的结构协议；离线测试可注入脚本化客户端。"""

    async def chat_with_tools(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """接收原生消息/工具参数，返回 M0 定义的 assistant、finish_reason 与 usage。"""
        ...


@dataclass(frozen=True)
class SubagentResult:
    """仅返回最终文字和审计计数；不向父循环暴露或注入子消息栈。"""

    content: str
    turns_used: int
    tool_calls_executed: int
    prompt_tokens: int
    completion_tokens: int
    hit_max_turns: bool


class SubagentRunner:
    """每次运行新建局部历史，复用父 HookBus，工具池物理移除全部派生入口。"""

    def __init__(
        self,
        llm_client: ChatClientProtocol,
        hook_bus: HookBus,
        tool_schemas: Sequence[dict[str, Any]],
        tool_handlers: Mapping[str, ToolHandler],
        max_turns: int = 6,
        blocked_tool_names: AbstractSet[str] = SPAWN_TOOL_NAMES,
    ) -> None:
        """快照工具池并强制深度=1；自定义黑名单只能增补，不能解除默认派生禁令。"""
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError("max_turns 必须为正整数")
        self._llm_client = llm_client
        self._hook_bus = hook_bus
        self._max_turns = max_turns
        blocked = SPAWN_TOOL_NAMES | frozenset(blocked_tool_names)

        def is_blocked(name: str) -> bool:
            """同时封锁原始名和常见 MCP 命名空间后的派生入口。"""
            return name in blocked or re.split(r"__|[.:/]", name)[-1] in blocked

        removed: set[str] = set()
        schemas: list[dict[str, Any]] = []
        for schema in tool_schemas:
            name = schema.get("function", {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("工具 schema 必须包含非空 function.name")
            if is_blocked(name):
                removed.add(name)
            else:
                schemas.append(deepcopy(schema))
        self._tool_schemas = schemas
        self._tool_handlers: dict[str, ToolHandler] = {}
        for name, handler in tool_handlers.items():
            if is_blocked(name):
                removed.add(name)
            else:
                self._tool_handlers[name] = handler
        _logger.info(json.dumps({
            "event": "subagent.tools_filtered", "removed": sorted(removed),
            "remaining_schemas": len(schemas), "remaining_handlers": len(self._tool_handlers),
            "max_turns": max_turns, "delegation_depth": 1,
        }, ensure_ascii=False))

    async def run(
        self,
        task: str,
        *,
        system_prompt: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> SubagentResult:
        """有限轮执行；全部工具经父级安全策略与同 ID 回填，最终只返回单份浓缩结论。"""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("子任务必须是非空文本")
        sub_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt if system_prompt is not None else (
                "你是隔离的调查子 Agent。只执行当前任务，遵守工具安全边界；"
                "最终给出精炼结论并区分执行证据与推测。不得派生子 Agent。"
            )},
            {"role": "user", "content": task},
        ]
        prompt_tokens = 0
        completion_tokens = 0
        tool_calls_executed = 0
        last_content = ""
        _logger.info(json.dumps({"event": "subagent.started", "max_turns": self._max_turns}))
        for turn in range(1, self._max_turns + 1):
            # 每次传快照，客户端不能持有/修改本地历史或私有 schema 以复活已剥离工具。
            result = await self._llm_client.chat_with_tools(
                cast(list[ChatCompletionMessageParam], deepcopy(sub_messages)),
                tools=cast(list[ChatCompletionToolParam], deepcopy(self._tool_schemas)),
            )
            prompt_tokens += result["usage"]["prompt_tokens"]
            completion_tokens += result["usage"]["completion_tokens"]
            assistant = _prepare_assistant(result["assistant"])
            tool_calls = assistant.get("tool_calls")
            content = assistant.get("content")
            if isinstance(content, str) and content.strip():
                last_content = content
            sub_messages.append(assistant)
            _logger.info(json.dumps({
                "event": "subagent.turn", "turn": turn,
                "messages": len(sub_messages), "tool_calls": len(tool_calls or []),
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            }))
            if not tool_calls:
                _logger.info(json.dumps({
                    "event": "subagent.completed", "turns_used": turn, "hit_max_turns": False,
                    "tool_calls_executed": tool_calls_executed,
                }))
                return SubagentResult(
                    content=last_content or "子任务结束，但未提供文字结论。",
                    turns_used=turn, tool_calls_executed=tool_calls_executed,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    hit_max_turns=False,
                )
            outputs = await execute_tool_calls_with_hooks(
                tool_calls, self._tool_handlers, hook_bus=self._hook_bus, context=context
            )
            sub_messages.extend(outputs)
            # 计数的是经 Hook 执行器处理的调用，包含被拒绝或失败的调用。
            tool_calls_executed += len(outputs)
        _logger.warning(json.dumps({
            "event": "subagent.completed", "turns_used": self._max_turns,
            "hit_max_turns": True, "tool_calls_executed": tool_calls_executed,
        }))
        return SubagentResult(
            content=f"[MAX_TURNS] 子任务达到 {self._max_turns} 轮上限；"
                    + (last_content or "尚无最终结论，请审计已取得的工具证据。"),
            turns_used=self._max_turns, tool_calls_executed=tool_calls_executed,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, hit_max_turns=True,
        )


def _prepare_assistant(message: dict[str, Any]) -> dict[str, Any]:
    """复制原生 assistant 并清理空调用字段，防止污染客户端结果或兼容 API 历史。"""
    assistant = deepcopy(message)
    if assistant.get("role") != "assistant":
        raise ValueError("子 Agent 客户端必须返回 assistant 消息")
    calls = assistant.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise ValueError("assistant.tool_calls 必须为列表")
    if not calls:
        assistant.pop("tool_calls", None)
    return assistant
