"""本地实时 Trace 与可选 PG 批量写入；任何落库失败都保留本地现场并明确报告。"""

import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys
from threading import Lock
from typing import Any, Literal

from psycopg.types.json import Jsonb

from codesentinel.config import get_settings
from codesentinel.db.postgres import AsyncConnection

TraceStage = Literal["INTAKE", "RAG", "COMPACT", "WORKER_LLM", "HOOK_TOOL", "GOAL_JUDGE", "EXIT"]
_logger = logging.getLogger(__name__)


def _utc_now() -> str:
    """生成带 UTC 时区的 ISO-8601 时间，避免依赖宿主机本地时区。"""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TraceSpan:
    """节点/工具审计记录；detail 保存原始输入输出，不能静默截断失败证据。"""

    session_id: str
    turn_index: int
    stage: TraceStage
    action_name: str
    duration_ms: int
    token_delta: int = 0
    is_error: bool = False
    detail: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        """返回完整序列化副本，外部修改不会改变已记录的 Span。"""
        return asdict(self)


class TraceRecorder:
    """一会话一 JSONL；本地写成功后保留内存副本，PG 提交成功后才推进刷新游标。"""

    def __init__(self, session_id: str, transcripts_dir: Path | None = None) -> None:
        """拒绝路径穿越与 Windows 设备名，确保文件名不会越出归档目录。"""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", session_id):
            raise ValueError("session_id 必须为 1~64 位安全文件名字符")
        if session_id.upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]}:
            raise ValueError("session_id 不能使用 Windows 保留设备名")
        directory = transcripts_dir if transcripts_dir is not None else get_settings().runtime_dir / ".transcripts"
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.transcript_path = directory / f"{session_id}.jsonl"
        if not self.transcript_path.resolve().is_relative_to(directory):
            raise ValueError("Trace 文件越出归档目录")
        self._spans: list[TraceSpan] = []
        self._flushed_count = 0
        self._write_lock = Lock()
        self._flush_lock = asyncio.Lock()

    @property
    def spans(self) -> list[TraceSpan]:
        """返回审计快照，不暴露内部可变 detail 字典。"""
        return deepcopy(self._spans)

    def _append(self, record: dict[str, Any]) -> None:
        """每条记录单独追加并关闭文件；序列化/权限错误直接上抛，禁止伪装持久化成功。"""
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self._write_lock, self.transcript_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()

    def record_span(
        self, turn_index: int, stage: TraceStage, action_name: str, *,
        duration_ms: int, token_delta: int = 0, is_error: bool = False,
        detail: dict[str, Any] | None = None,
    ) -> TraceSpan:
        """实时追加完整 Span 并输出结构化指标日志，日志不重复打印大块证据正文。"""
        if stage not in {"INTAKE", "RAG", "COMPACT", "WORKER_LLM", "HOOK_TOOL", "GOAL_JUDGE", "EXIT"}:
            raise ValueError("未知 Trace stage")
        if turn_index < 0 or duration_ms < 0 or token_delta < 0:
            raise ValueError("Trace 轮次、耗时与 Token 增量不能为负")
        span = TraceSpan(
            self.session_id, turn_index, stage, action_name, duration_ms,
            token_delta, is_error, deepcopy(detail or {}),
        )
        self._append({"record_type": "span", **span.to_dict()})
        self._spans.append(span)
        _logger.info(json.dumps({
            "event": "trace.span", "session_id": self.session_id, "turn_index": turn_index,
            "stage": stage, "action_name": action_name, "duration_ms": duration_ms,
            "token_delta": token_delta, "is_error": is_error,
        }))
        return deepcopy(span)

    def save_transcript_snapshot(
        self, *, status: str, messages: Sequence[dict[str, Any]], final_answer: str = "",
        error: str = "", meta: dict[str, Any] | None = None,
    ) -> Path:
        """完整保存消息、终态与失败原因；不折叠、不摘要、不丢弃大工具结果。"""
        self._append({
            "record_type": "transcript_snapshot", "session_id": self.session_id,
            "created_at": _utc_now(), "status": status, "messages": list(messages),
            "final_answer": final_answer, "error": error, "meta": dict(meta or {}),
        })
        return self.transcript_path

    async def flush_to_postgres(
        self, pg_dsn: str, *, session: Mapping[str, Any] | None = None, latency_ms: int = 0,
    ) -> int:
        """通过 psycopg 异步事务批量写未提交 Span；错误上抛且刷新游标不推进。"""
        async with self._flush_lock:
            pending = self._spans[self._flushed_count:]
            if not pending:
                return 0
            try:
                if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
                    raise RuntimeError("PG Trace 写入需要 Windows SelectorEventLoop")
                async with await AsyncConnection.connect(pg_dsn, connect_timeout=5) as connection:
                    if session is not None:
                        await connection.execute(
                            """INSERT INTO diagnostic_sessions
                            (session_id, mode, status, goal_condition, consecutive_blocks, prompt_tokens,
                             completion_tokens, total_latency_ms, final_report)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                            ON CONFLICT (session_id) DO UPDATE SET
                              mode=EXCLUDED.mode, status=EXCLUDED.status, goal_condition=EXCLUDED.goal_condition,
                              consecutive_blocks=EXCLUDED.consecutive_blocks, prompt_tokens=EXCLUDED.prompt_tokens,
                              completion_tokens=EXCLUDED.completion_tokens, total_latency_ms=EXCLUDED.total_latency_ms,
                              final_report=EXCLUDED.final_report, updated_at=NOW()""",
                            (self.session_id, session["mode"], session["status"], session.get("goal_condition"),
                             session.get("consecutive_blocks", 0), session["prompt_tokens"], session["completion_tokens"],
                             latency_ms, Jsonb({"final_answer": session["final_answer"], "last_error": session["last_error"],
                                                "goal_reason": session.get("goal_reason", "")})),
                        )
                    async with connection.cursor() as cursor:
                        await cursor.executemany(
                            "INSERT INTO session_trace_spans "
                            "(session_id, turn_index, stage, action_name, duration_ms, token_delta, is_error, detail, created_at) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                            [
                                (span.session_id, span.turn_index, span.stage, span.action_name,
                                 span.duration_ms, span.token_delta, span.is_error, Jsonb(span.detail), span.created_at)
                                for span in pending
                            ],
                        )
                self._flushed_count += len(pending)
                return len(pending)
            except Exception as error:
                self.record_span(
                    0, "EXIT", "trace.postgres_flush", duration_ms=0, is_error=True,
                    detail={"error_type": type(error).__name__, "error": str(error)},
                )
                raise
