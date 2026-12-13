"""后台任务只写通知队列，消息回注由图的单线程安全点负责。"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from codesentinel.harness.protocol import ToolEnvelope


@dataclass(frozen=True)
class BackgroundTaskNotice:
    """记录成功、失败或取消的完整后台现场。"""

    task_id: str
    label: str
    status: Literal["completed", "failed", "cancelled"]
    envelope: ToolEnvelope
    duration_ms: int
    finished_at: str


class BackgroundTaskManager:
    """供同一事件循环派发和收取任务，绝不持有会话消息引用。"""

    def __init__(self) -> None:
        """创建独立在途表、FIFO 队列与唤醒事件。"""
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._labels: dict[str, str] = {}
        self._awaitables: dict[str, asyncio.Future[ToolEnvelope]] = {}
        self._queue: asyncio.Queue[BackgroundTaskNotice] = asyncio.Queue()
        self._ready_event = asyncio.Event()

    def submit(
        self, label: str,
        coro_factory: Callable[[], Awaitable[ToolEnvelope]] | Awaitable[ToolEnvelope],
        *, task_id: str | None = None,
    ) -> str:
        """后台执行并入队；取消即使发生在协程启动前也保证产生通知。"""
        if not isinstance(label, str) or not label.strip():
            raise ValueError("后台任务 label 不能为空")
        identifier = task_id if task_id is not None else uuid4().hex
        if not identifier or identifier in self._tasks:
            raise ValueError("task_id 不能为空或与在途任务重复")
        started = perf_counter()
        begun = False
        notified = False

        def publish(status: Literal["completed", "failed", "cancelled"], envelope: ToolEnvelope) -> None:
            """每个任务恰好一次发布不可变通知，不持有任何会话引用。"""
            nonlocal notified
            if notified:
                return
            notified = True
            self._queue.put_nowait(BackgroundTaskNotice(
                identifier, label, status, envelope,
                int((perf_counter() - started) * 1000), datetime.now(timezone.utc).isoformat(),
            ))
            self._ready_event.set()

        async def runner() -> None:
            """执行工厂或传入 awaitable，将普通异常转换为失败信封。"""
            nonlocal begun
            begun = True
            try:
                envelope = await (coro_factory() if callable(coro_factory) else coro_factory)
                if not isinstance(envelope, ToolEnvelope):
                    raise TypeError("后台探针必须返回 ToolEnvelope")
                envelope.to_json()
                publish("completed" if envelope.ok else "failed", envelope)
            except asyncio.CancelledError:
                publish("cancelled", ToolEnvelope.failure("EXEC_ERROR", "后台任务已取消", meta={"cancelled": True}))
                raise
            except Exception as error:
                publish("failed", ToolEnvelope.failure("EXEC_ERROR", str(error), meta={"error_type": type(error).__name__}))

        def finished(task: asyncio.Task[None]) -> None:
            """处理启动前取消，并按任务身份释放索引，防旧回调误删新任务。"""
            if task.cancelled() and not begun:
                if asyncio.iscoroutine(coro_factory):
                    coro_factory.close()
                elif isinstance(coro_factory, asyncio.Future):
                    coro_factory.cancel()
                publish("cancelled", ToolEnvelope.failure("EXEC_ERROR", "后台任务启动前已取消", meta={"cancelled": True}))
            if self._tasks.get(identifier) is task:
                self._tasks.pop(identifier, None)
                self._labels.pop(identifier, None)
                self._awaitables.pop(identifier, None)
            self._ready_event.set()

        task = asyncio.create_task(runner(), name=f"codesentinel:{identifier}")
        self._tasks[identifier] = task
        self._labels[identifier] = label
        if isinstance(coro_factory, asyncio.Future):
            self._awaitables[identifier] = coro_factory
        task.add_done_callback(finished)
        return identifier

    def has_running(self) -> bool:
        """返回是否仍有未结束任务。"""
        return self.running_count() > 0

    def running_count(self) -> int:
        """只统计尚未完成的任务，避免完成回调的调度时差。"""
        return sum(not task.done() for task in self._tasks.values())

    def running_labels(self) -> list[str]:
        """返回当前在途任务标签快照。"""
        return [self._labels[key] for key, task in self._tasks.items() if not task.done()]

    def has_pending_notifications(self) -> bool:
        """已完成尚未回注的结果同样阻止裁判提前结单。"""
        return not self._queue.empty()

    def drain_notifications(self) -> list[BackgroundTaskNotice]:
        """非阻塞排空队列；仅主图安全点消费后才修改消息。"""
        notices: list[BackgroundTaskNotice] = []
        while not self._queue.empty():
            notices.append(self._queue.get_nowait())
        self._ready_event.clear()
        return notices

    async def wait_next(self, timeout: float | None = None) -> list[BackgroundTaskNotice]:
        """已有结果立即收取，否则等待唤醒；超时返回空批次。"""
        if timeout is not None and timeout <= 0:
            raise ValueError("等待超时必须大于零")
        if self._queue.empty() and self.has_running():
            self._ready_event.clear()
            try:
                await asyncio.wait_for(self._ready_event.wait(), timeout)
            except TimeoutError:
                return []
        return self.drain_notifications()

    async def cancel_all(self) -> None:
        """等待所有残留任务终结；保留通知，供退出审计排空落盘。"""
        tasks = list(self._tasks.values())
        awaitables = list(self._awaitables.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        for awaitable in awaitables:
            if not awaitable.done():
                awaitable.cancel()
        await asyncio.gather(*tasks, *awaitables, return_exceptions=True)
        # 已完成 Task 的 done callback 可能尚未被调度；退出保证任务表同步排空。
        for identifier, task in list(self._tasks.items()):
            if task in tasks and task.done():
                self._tasks.pop(identifier, None)
                self._labels.pop(identifier, None)
                self._awaitables.pop(identifier, None)


def format_notices_message(notices: Sequence[BackgroundTaskNotice]) -> dict[str, Any]:
    """使用单条 user 结构化消息回注，绝不伪造同步 tool_call_id。"""
    payload = [{**asdict(notice), "envelope": notice.envelope.to_json()} for notice in notices]
    return {"role": "user", "name": "codesentinel_background", "content": "<background-results>\n" + json.dumps(payload, ensure_ascii=False) + "\n</background-results>"}
