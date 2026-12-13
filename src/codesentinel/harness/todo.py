"""诊断任务板；只维护本地不变式与提醒文本，不额外请求 LLM。"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
import logging
from typing import Any, Literal

TodoStatus = Literal["pending", "in_progress", "completed", "blocked"]
_STATUSES = frozenset({"pending", "in_progress", "completed", "blocked"})
_logger = logging.getLogger(__name__)


@dataclass
class TodoItem:
    """任务数据；进入任务板时统一校验，外部持有的对象不会成为内部可变别名。"""

    id: str
    title: str
    status: TodoStatus = "pending"
    note: str = ""


class TodoManager:
    """原子更新有限任务列表，至多一项进行中；达到轮次阈值只生成顺风车提醒。"""

    def __init__(self, max_items: int = 12, nudge_interval_turns: int = 3) -> None:
        """拒绝非正整数上限；每个管理器持有独立任务快照和轮次计数。"""
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (max_items, nudge_interval_turns)):
            raise ValueError("任务数量上限与提醒间隔必须为正整数")
        self.max_items = max_items
        self.nudge_interval_turns = nudge_interval_turns
        self.turns_since_update = 0
        self._items: list[TodoItem] = []

    def update_todos(self, items: Sequence[TodoItem | dict[str, Any]]) -> list[TodoItem]:
        """先验证全批次再替换任务板；失败不修改旧状态，返回值也不能旁路修改内部。"""
        if len(items) > self.max_items:
            raise ValueError(f"任务数不能超过 {self.max_items}")
        validated: list[TodoItem] = []
        ids: set[str] = set()
        for item in items:
            if isinstance(item, TodoItem):
                candidate = replace(item)
            elif isinstance(item, dict):
                if set(item) - {"id", "title", "status", "note"}:
                    raise ValueError("任务包含未知字段")
                try:
                    candidate = TodoItem(**item)
                except TypeError as error:
                    raise ValueError("任务必须包含 id 和 title") from error
            else:
                raise ValueError("任务必须是 TodoItem 或字典")
            if not isinstance(candidate.id, str) or not candidate.id.strip() or candidate.id in ids:
                raise ValueError("任务 ID 必须非空且唯一")
            if not isinstance(candidate.title, str) or not candidate.title.strip():
                raise ValueError("任务标题必须为非空字符串")
            if not isinstance(candidate.status, str) or candidate.status not in _STATUSES:
                raise ValueError("未知任务状态")
            if not isinstance(candidate.note, str):
                raise ValueError("任务 note 必须为字符串")
            ids.add(candidate.id)
            validated.append(candidate)
        if sum(item.status == "in_progress" for item in validated) > 1:
            raise ValueError("同一时刻最多只能有一个 in_progress 任务")
        self._items = validated
        self.turns_since_update = 0
        _logger.info(json.dumps({
            "event": "todo.updated", "items": len(validated),
            "states": {status: sum(item.status == status for item in validated)
                       for status in sorted(_STATUSES)},
            "turns_since_update": 0,
        }))
        return [replace(item) for item in validated]

    def tick_turn(self) -> int:
        """递增一轮并返回距最近更新的轮数，不调用模型或修改任务状态。"""
        self.turns_since_update += 1
        return self.turns_since_update

    def has_incomplete(self) -> bool:
        """pending、in_progress 与 blocked 均未完成；空板或全部 completed 返回假。"""
        return any(item.status != "completed" for item in self._items)

    def build_nudge_if_needed(self) -> str | None:
        """达到阈值后返回未完成项摘要，直到显式更新任务板才重置计数。"""
        if not self.has_incomplete() or self.turns_since_update < self.nudge_interval_turns:
            return None
        pending = [item for item in self._items if item.status != "completed"]
        _logger.info(json.dumps({
            "event": "todo.nudge", "turns_since_update": self.turns_since_update,
            "incomplete": len(pending),
        }))
        summary = "; ".join(self._render_item(item) for item in pending)
        return f"[TODO 提醒] 已连续 {self.turns_since_update} 轮未更新任务板，请核对：{summary}"

    @staticmethod
    def _render_item(item: TodoItem) -> str:
        """将标题压成单行，控制顺风车上下文长度，不携带任意长的笔记。"""
        title = " ".join(item.title.split())[:100]
        return f"{item.id}[{item.status}] {title}"

    def render_summary(self) -> str:
        """渲染紧凑任务快照；空板返回明确提示。"""
        return "; ".join(self._render_item(item) for item in self._items) or "（暂无任务）"
