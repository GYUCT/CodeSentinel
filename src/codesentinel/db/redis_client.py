"""Redis 连接生命周期与会话预算计数；不实现后续 Harness 的预算决策。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging

from redis.asyncio import Redis

from codesentinel.config import Settings, get_settings


_logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_redis_client(settings: Settings | None = None) -> AsyncIterator[Redis]:
    """创建有超时的真实异步连接，退出必关闭连接池；不在导入时联网。"""
    config = settings if settings is not None else get_settings()
    url = config.redis_url.get_secret_value()
    if not url:
        raise ValueError("请先在 .env 配置 REDIS_URL")
    client = Redis.from_url(
        url, decode_responses=True, socket_connect_timeout=5.0, socket_timeout=5.0
    )
    try:
        yield client
    finally:
        await client.aclose()


def token_budget_key(session_id: str) -> str:
    """返回独立命名空间的预算键；空会话标识会被拒绝，避免不同会话串账。"""
    if not session_id.strip():
        raise ValueError("session_id 不能为空")
    return f"codesentinel:token_budget:{session_id}"


async def check_redis_health(settings: Settings | None = None) -> bool:
    """执行真实 PING；网络与认证错误上抛，仅将服务响应转换为布尔值。"""
    async with open_redis_client(settings) as client:
        healthy = bool(await client.ping())
    _logger.info(json.dumps({"event": "redis.health", "ping": healthy}))
    return healthy


async def add_and_check_token_budget(
    session_id: str,
    delta: int,
    budget: int,
    *,
    client: Redis | None = None,
    settings: Settings | None = None,
) -> tuple[int, bool]:
    """以单条 INCRBY 原子记账并判断该次返回值是否 <= 预算；超限也保留用量。

    不采用 GET 后 SET，也不自动过期/回滚已消费 Token；会话清理由调用方负责。
    """
    key = token_budget_key(session_id)
    if delta < 0 or budget < 0:
        raise ValueError("delta 与 budget 必须非负")
    if client is None:
        async with open_redis_client(settings) as owned_client:
            return await add_and_check_token_budget(
                session_id, delta, budget, client=owned_client
            )
    total = int(await client.incrby(key, delta))
    within_budget = total <= budget
    _logger.info(json.dumps({
        "event": "redis.token_budget_incremented",
        "session_id": session_id,
        "delta": delta,
        "total": total,
        "budget": budget,
        "within_budget": within_budget,
    }))
    return total, within_budget
