"""PG 异步连接池与幂等建表；可用 python -m codesentinel.db.postgres 初始化。"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
import json
import logging
import sys

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import TupleRow
from psycopg_pool import AsyncConnectionPool

from codesentinel.config import Settings, get_settings


# 必须在 asyncio.run/pytest 创建事件循环之前设置；已运行的 Proactor 无法靠策略替换。
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

_logger = logging.getLogger(__name__)


async def _configure_vector(connection: AsyncConnection[TupleRow]) -> None:
    """扩展由引导连接提前提交；池内每条新连接仅注册适配器，保持事务空闲。"""
    await register_vector_async(connection)


@asynccontextmanager
async def open_postgres_pool(
    settings: Settings | None = None,
) -> AsyncIterator[AsyncConnectionPool[AsyncConnection[TupleRow]]]:
    """先提交 vector 扩展再开池；退出必关池，不在不同事件循环间共享连接。"""
    config = settings if settings is not None else get_settings()
    dsn = config.pg_dsn.get_secret_value()
    if not dsn:
        raise ValueError("请先在 .env 配置 PG_DSN")
    if sys.platform == "win32" and isinstance(
        asyncio.get_running_loop(), asyncio.ProactorEventLoop
    ):
        raise RuntimeError("psycopg 需要 SelectorEventLoop；请在启动事件循环前导入本模块")

    # 独立引导连接使首次装扩展的错误直接可见，避免 configure 重试掩盖根因。
    async with await AsyncConnection.connect(
        dsn, autocommit=True, connect_timeout=5
    ) as bootstrap:
        await bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    _logger.info(json.dumps({"event": "pg.vector_extension_ready"}))

    pool = AsyncConnectionPool[AsyncConnection[TupleRow]](
        conninfo=dsn,
        min_size=1,
        max_size=4,
        open=False,
        timeout=10.0,
        kwargs={"autocommit": True, "connect_timeout": 5},
        configure=_configure_vector,
    )
    try:
        await pool.open(wait=True, timeout=10.0)
        yield pool
    finally:
        await pool.close()


async def init_db_schema(settings: Settings | None = None) -> None:
    """在单一事务中执行随包发布的原始四表 DDL；重复运行不删除已有数据。"""
    schema = files("codesentinel.db").joinpath("schema.sql").read_text(encoding="utf-8")
    async with open_postgres_pool(settings) as pool:
        async with pool.connection() as connection:
            async with connection.transaction():
                await connection.execute(schema, prepare=False)
    _logger.info(json.dumps({"event": "pg.schema_initialized", "tables": 4}))


async def check_pg_health(settings: Settings | None = None) -> dict[str, str | bool]:
    """查询真实服务器版本与 vector 版本；连接失败上抛，绝不返回伪健康状态。"""
    async with open_postgres_pool(settings) as pool:
        async with pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT version(), "
                "(SELECT extversion FROM pg_extension WHERE extname = 'vector')"
            )
            row = await cursor.fetchone()
    if row is None:
        raise RuntimeError("PostgreSQL 健康查询未返回记录")
    health: dict[str, str | bool] = {
        "postgres_version": str(row[0]),
        "vector_ready": row[1] is not None,
        "vector_version": str(row[1]) if row[1] is not None else "",
    }
    _logger.info(json.dumps({"event": "pg.health", **health}, ensure_ascii=False))
    return health


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(init_db_schema())

