"""DeepSeek 原生非流式聊天适配；M0 仅暴露消息与用量，不驱动 Agent 循环。"""

import asyncio
import json
import logging
from time import perf_counter
from types import TracebackType
from typing import Any, TypedDict

from openai import APIStatusError, AsyncOpenAI, NOT_GIVEN
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat

from codesentinel.config import Settings, get_settings


_logger = logging.getLogger(__name__)


class PromptTooLongError(RuntimeError):
    """统一表示 HTTP 400 上下文超长；保留异常链供后续 M2 自愈判断。"""

    @classmethod
    def from_api_error(cls, error: APIStatusError) -> "PromptTooLongError | None":
        """仅映射上下文容量错误，不误吞鉴权错误或非法 max_tokens 参数。"""
        if error.status_code != 400:
            return None
        detail = f"{error} {error.body}".casefold()
        explicit = any(marker in detail for marker in (
            "maximum context length", "prompt_too_long", "context_length_exceeded"
        ))
        token_overflow = "tokens" in detail and any(marker in detail for marker in (
            "exceed", "too many", "over the limit", "context length",
            "token limit", "maximum allowed", "maximum number",
        ))
        if explicit or token_overflow:
            return cls("请求超过模型上下文容量；需压缩消息后再重试")
        return None


class ChatUsage(TypedDict):
    """服务端报告的 Token 用量；未返回 usage 时为零，不伪造实际消费。"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResult(TypedDict):
    """保留原生 assistant 消息、结束原因与用量；工具参数维持原始 JSON 字符串。"""

    assistant: dict[str, Any]
    finish_reason: str
    usage: ChatUsage


class DeepSeekChatClient:
    """封装原生 Tool Calling；关闭 SDK 隐式重试，429/502/503 最多额外重试三次。"""

    def __init__(self, settings: Settings | None = None) -> None:
        """从配置创建客户端；不会在构造时请求 API，未配置 Key 则立即拒绝。"""
        self._settings = settings if settings is not None else get_settings()
        key = self._settings.llm_api_key.get_secret_value()
        if not key or key == "sk-your-deepseek-api-key":
            raise ValueError("请先在 .env 配置真实 LLM_API_KEY")
        self._client = AsyncOpenAI(
            api_key=key,
            base_url=self._settings.llm_base_url,
            timeout=60.0,
            max_retries=0,
        )

    async def chat_with_tools(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """非流式请求；原样保留每个工具调用 ID/名称/参数及 content=None 的语义。"""
        started = perf_counter()
        for attempt in range(4):
            try:
                completion = await self._client.chat.completions.create(
                    model=self._settings.llm_model,
                    messages=messages,
                    tools=tools if tools else NOT_GIVEN,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format if response_format is not None else NOT_GIVEN,
                )
                break
            except APIStatusError as error:
                mapped = PromptTooLongError.from_api_error(error)
                if mapped is not None:
                    _logger.warning(json.dumps({"event": "llm.context_limit", "status": 400}))
                    raise mapped from error
                if error.status_code not in {429, 502, 503} or attempt == 3:
                    raise
                delay = float(2 ** attempt)
                _logger.warning(json.dumps({
                    "event": "llm.retry",
                    "status": error.status_code,
                    "retry": attempt + 1,
                    "delay_seconds": delay,
                }))
                await asyncio.sleep(delay)

        if not completion.choices:
            raise RuntimeError("DeepSeek 返回空 choices")
        choice = completion.choices[0]
        assistant = choice.message.model_dump(mode="json", exclude_none=True)
        # exclude_none 清理无意义空字段，但必须恢复工具调用时合法的空 content。
        assistant["content"] = choice.message.content
        assistant.setdefault("tool_calls", [])
        raw_usage = completion.usage
        usage: ChatUsage = {
            "prompt_tokens": raw_usage.prompt_tokens if raw_usage is not None else 0,
            "completion_tokens": raw_usage.completion_tokens if raw_usage is not None else 0,
            "total_tokens": raw_usage.total_tokens if raw_usage is not None else 0,
        }
        _logger.info(json.dumps({
            "event": "llm.completed",
            "model": self._settings.llm_model,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
            "finish_reason": choice.finish_reason,
            "tool_calls": len(assistant["tool_calls"]),
            **usage,
        }))
        return {
            "assistant": assistant,
            "finish_reason": choice.finish_reason,
            "usage": usage,
        }

    async def aclose(self) -> None:
        """释放 HTTP 连接；调用方应在 finally 或异步上下文退出时关闭。"""
        await self._client.close()

    async def __aenter__(self) -> "DeepSeekChatClient":
        """允许以 async with 管理 HTTP 连接的生命周期。"""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """退出时始终释放连接，原始异常继续传播。"""
        await self.aclose()
