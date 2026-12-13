"""四阶段 Hook 与逐调用配对执行；任何普通执行错误都必须变成同 ID 的 tool 结果。"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import json
import logging
from time import perf_counter
from typing import Any, Literal

HookEvent = Literal["UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"]
HookFn = Callable[..., str | None | Awaitable[str | None]]
ToolHandler = Callable[[dict[str, Any]], str | Awaitable[str]]

_EVENTS = frozenset({"UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"})
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HookDecision:
    """不可变的前置裁决；拒绝理由由执行器转换为配对的错误消息。"""

    blocked: bool
    reason: str = ""
    hook_name: str = ""


class HookBus:
    """按注册顺序调度同步/异步钩子；前置异常从严拒绝，其余阶段隔离单钩子失败。"""

    def __init__(self) -> None:
        """创建独立注册表，不共享不同会话的可变钩子列表。"""
        self._hooks: dict[HookEvent, list[tuple[str, HookFn]]] = {
            event: [] for event in ("UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")
        }

    def register(self, event: HookEvent, fn: HookFn, *, name: str | None = None) -> None:
        """追加命名钩子；拒绝未知阶段或不可调用对象，不悄悄丢失注册。"""
        if event not in _EVENTS:
            raise ValueError(f"未知 Hook 事件: {event}")
        if not callable(fn):
            raise TypeError("Hook 必须可调用")
        hook_name = name if name is not None else getattr(fn, "__name__", type(fn).__name__)
        self._hooks[event].append((hook_name, fn))

    def list_hooks(self, event: HookEvent) -> list[str]:
        """返回注册名称副本，调用方无法借此修改真实执行顺序。"""
        if event not in _EVENTS:
            raise ValueError(f"未知 Hook 事件: {event}")
        return [name for name, _ in self._hooks[event]]

    async def emit_pre_tool_use(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_call_id: str,
        context: dict[str, Any] | None = None,
    ) -> HookDecision:
        """遇第一个非空拒绝理由立即短路；策略异常也阻断，禁止异常导致绕过。"""
        for name, fn in tuple(self._hooks["PreToolUse"]):
            try:
                result = await _invoke_hook(
                    fn, tool_name=tool_name, tool_args=tool_args,
                    tool_call_id=tool_call_id, context=context,
                )
            except Exception as error:
                result = f"安全钩子 {name} 异常 ({type(error).__name__})，已从严阻断"
            if result:
                _logger.warning(json.dumps({
                    "event": "hook.pre_tool_blocked", "hook_name": name,
                    "tool_name": tool_name, "tool_call_id": tool_call_id, "reason": result,
                }, ensure_ascii=False))
                return HookDecision(True, result, name)
        return HookDecision(False)

    async def emit(self, event: HookEvent, **kwargs: Any) -> list[str]:
        """执行指定阶段的全部钩子并收集文本；单钩子失败记日志后继续其余钩子。

        真实前置授权必须调用 emit_pre_tool_use，不能将此通知接口当作安全裁决。
        """
        if event not in _EVENTS:
            raise ValueError(f"未知 Hook 事件: {event}")
        outputs: list[str] = []
        for name, fn in tuple(self._hooks[event]):
            try:
                result = await _invoke_hook(fn, **kwargs)
                if result:
                    outputs.append(result)
            except Exception as error:
                _logger.error(json.dumps({
                    "event": "hook.callback_error", "stage": event, "hook_name": name,
                    "error_type": type(error).__name__,
                }))
        return outputs


async def _invoke_hook(fn: HookFn, **kwargs: Any) -> str | None:
    """统一同步返回值与 Awaitable，并拒绝容易被误当成授权结果的非文本值。"""
    result = fn(**kwargs)
    if inspect.isawaitable(result):
        result = await result
    if result is not None and not isinstance(result, str):
        raise TypeError("Hook 只能返回 str 或 None")
    return result


async def execute_tool_call_with_hooks(
    tool_call: dict[str, Any],
    tool_handlers: Mapping[str, ToolHandler],
    hook_bus: HookBus,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """每个合法调用 ID 恰好产生一个 tool 结果；解析/查找/策略/handler 错误均不丢配对。

    缺少有效 ID 时无法合法配对，直接报告协议错误；取消与进程退出仍按 Python 语义传播。
    """
    call_id = tool_call.get("id")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("工具调用缺少有效原始 id，不能伪造 tool_call_id")
    message: dict[str, Any] = {"role": "tool", "tool_call_id": call_id, "content": ""}
    try:
        function = tool_call["function"]
        tool_name = function["name"]
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("工具名必须为非空字符串")
        # OpenAI 的原生 arguments 是 JSON 字符串；数组、null、标量均不符合对象契约。
        arguments = function["arguments"]
        if not isinstance(arguments, str):
            raise ValueError("工具 arguments 必须为 JSON 字符串")
        tool_args = json.loads(arguments)
        if not isinstance(tool_args, dict):
            raise ValueError("工具 arguments 必须解析为 JSON 对象")
    except Exception as error:
        message["content"] = f"[ERROR] 工具参数解析失败 ({type(error).__name__})"
        _logger.warning(json.dumps({
            "event": "tool.invalid_arguments", "tool_call_id": call_id,
            "error_type": type(error).__name__,
        }))
        return message

    if tool_name not in tool_handlers:
        message["content"] = f"[ERROR] 未知工具: {tool_name}"
        _logger.warning(json.dumps({
            "event": "tool.unknown", "tool_call_id": call_id, "tool_name": tool_name,
        }, ensure_ascii=False))
        return message

    decision = await hook_bus.emit_pre_tool_use(tool_name, tool_args, call_id, context)
    if decision.blocked:
        message["content"] = f"[BLOCKED] {decision.reason}"
        return message

    started = perf_counter()
    is_error = False
    try:
        output = tool_handlers[tool_name](tool_args)
        if inspect.isawaitable(output):
            output = await output
        if not isinstance(output, str):
            raise TypeError("ToolHandler 必须返回字符串")
    except Exception as error:
        is_error = True
        output = f"[ERROR] 工具 {tool_name} 执行失败 ({type(error).__name__}): {error}"
    duration_ms = (perf_counter() - started) * 1000
    message["content"] = output
    await hook_bus.emit(
        "PostToolUse", tool_name=tool_name, tool_args=tool_args, tool_call_id=call_id,
        output=output, is_error=is_error, duration_ms=duration_ms, context=context,
    )
    _logger.info(json.dumps({
        "event": "tool.completed", "tool_name": tool_name, "tool_call_id": call_id,
        "is_error": is_error, "duration_ms": round(duration_ms, 3),
        "output_chars": len(output),
    }, ensure_ascii=False))
    return message


async def execute_tool_calls_with_hooks(
    tool_calls: Sequence[dict[str, Any]],
    tool_handlers: Mapping[str, ToolHandler],
    hook_bus: HookBus,
    context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """按输入顺序逐项执行并回填全部结果，避免一个普通失败吞掉同批后续调用。"""
    return [
        await execute_tool_call_with_hooks(call, tool_handlers, hook_bus, context)
        for call in tool_calls
    ]
