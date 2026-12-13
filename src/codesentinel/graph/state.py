"""M2 原生图状态；覆写 Reducer 为后续裁剪保留明确语义，不实现任何压缩。"""

from typing import Annotated, Any, Literal, NotRequired, TypedDict


def replace_messages(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """显式覆写消息栈；供后续模块真正缩短历史，绝不隐式追加消息。"""
    return list(incoming)


class CodeSentinelState(TypedDict):
    """最小诊断图状态；turn_index 从 1 开始表示当前 LLM 轮次。"""

    session_id: str
    mode: Literal["FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"]
    messages: Annotated[list[dict[str, Any]], replace_messages]
    turn_index: int
    max_turns: int
    prompt_tokens: int
    completion_tokens: int
    status: Literal["RUNNING", "COMPLETED", "MAX_TURNS", "ERROR", "ACHIEVED", "FAILED", "LIMIT_HALTED", "BUDGET_EXCEEDED"]
    final_answer: str
    last_error: str
    goal_condition: NotRequired[str]
    consecutive_blocks: NotRequired[int]
    stop_decision: NotRequired[str]
    goal_reason: NotRequired[str]
    background_notices_injected: NotRequired[int]
    rag_query: NotRequired[str]
    rag_retries: NotRequired[int]
    rag_top_score: NotRequired[float]
    rag_context: NotRequired[str]
    rag_hits: NotRequired[list[dict[str, Any]]]
