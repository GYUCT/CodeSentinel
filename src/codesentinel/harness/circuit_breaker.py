"""会话内连续失败保护；仅使用规范 JSON 与 SHA-256 生成稳定参数键。"""

import hashlib
import json
import logging
from typing import Any

from codesentinel.harness.hooks import HookBus

_logger = logging.getLogger(__name__)


class ToolCircuitBreaker:
    """同参数失败二次或同工具失败三次后阻断；由调用方在新会话开始时重置。"""

    def __init__(self, same_args_threshold: int = 2, same_tool_threshold: int = 3) -> None:
        """阈值必须是正整数，不能用零、布尔值或负数关闭保护。"""
        if any(type(value) is not int or value < 1 for value in (same_args_threshold, same_tool_threshold)):
            raise ValueError("熔断阈值必须是正整数")
        self.same_args_threshold = same_args_threshold
        self.same_tool_threshold = same_tool_threshold
        self._args_failures: dict[str, int] = {}
        self._tool_failures: dict[str, int] = {}
        self._attached_buses: list[HookBus] = []
        self.open_count = 0

    def _normalize_args_key(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        """严格规范字段顺序并哈希；不依赖 Python 的随机进程盐。"""
        canonical = json.dumps(tool_args, sort_keys=True, ensure_ascii=True, allow_nan=False)
        return hashlib.sha256(f"{tool_name}|{canonical}".encode("utf-8")).hexdigest()

    def check_before_call(self, tool_name: str, tool_args: dict[str, Any]) -> str | None:
        """达到任一阈值就返回明确换路提示；阻断本身不再增加失败计数。"""
        key = self._normalize_args_key(tool_name, tool_args)
        same_args = self._args_failures.get(key, 0)
        same_tool = self._tool_failures.get(tool_name, 0)
        if same_args >= self.same_args_threshold or same_tool >= self.same_tool_threshold:
            self.open_count += 1
            _logger.warning(json.dumps({
                "event": "circuit_breaker.open", "tool_name": tool_name,
                "args_key": key, "same_args_failures": same_args, "same_tool_failures": same_tool,
            }))
            return "[CIRCUIT_OPEN] 连续失败达到阈值；停止重复调用，请更换工具、参数或调查路径。"
        return None

    def record_outcome(self, tool_name: str, tool_args: dict[str, Any], *, is_error: bool) -> None:
        """执行成功清零该工具与本签名计数；失败累加，信封业务失败也必须计数。"""
        key = self._normalize_args_key(tool_name, tool_args)
        if is_error:
            self._args_failures[key] = self._args_failures.get(key, 0) + 1
            self._tool_failures[tool_name] = self._tool_failures.get(tool_name, 0) + 1
        else:
            self._args_failures[key] = 0
            self._tool_failures[tool_name] = 0
        _logger.info(json.dumps({
            "event": "circuit_breaker.outcome", "tool_name": tool_name, "args_key": key,
            "is_error": is_error, "args_failures": self._args_failures[key],
            "tool_failures": self._tool_failures[tool_name],
        }))

    def reset(self) -> None:
        """新会话显式清零；运行中的同一会话不能靠重复 attach 绕过熔断。"""
        self._args_failures.clear()
        self._tool_failures.clear()
        self.open_count = 0

    def attach_to(self, hook_bus: HookBus) -> None:
        """幂等挂载前置/后置钩子；拒绝用同名其他熔断器遮蔽当前计数器。"""
        if any(bus is hook_bus for bus in self._attached_buses):
            return
        if "circuit_breaker" in hook_bus.list_hooks("PreToolUse"):
            raise ValueError("HookBus 已存在其他 circuit_breaker，请显式传入同一实例")

        def before(tool_name: str, tool_args: dict[str, Any], **kwargs: Any) -> str | None:
            """前置检查同时兼容 M1 与 M2 的通用关键字参数。"""
            return self.check_before_call(tool_name, tool_args)

        def after(tool_name: str, tool_args: dict[str, Any], is_error: bool, **kwargs: Any) -> None:
            """使用执行器的结构化状态，不用自由文本猜测业务是否失败。"""
            self.record_outcome(tool_name, tool_args, is_error=is_error)

        hook_bus.register("PreToolUse", before, name="circuit_breaker")
        hook_bus.register("PostToolUse", after, name="circuit_breaker_tracker")
        self._attached_buses.append(hook_bus)
