"""BackendDiag 真实只读探针：数据库层只读事务、Redis 读命令与源码沙箱。"""

import json
from pathlib import Path
import re
from typing import Any

from redis.asyncio import Redis

from codesentinel.db.postgres import AsyncConnection
from codesentinel.graph.mvp_tools import _files_under
from codesentinel.harness.security import _mask_sql, validate_readonly_sql, validate_workspace_path


def _explain_statement(sql: str) -> str:
    """统一 EXPLAIN 前缀，额外拒绝 ANALYZE，所有校验均早于数据库连接。"""
    reason = validate_readonly_sql(sql)
    if reason:
        raise ValueError(reason)
    masked, _ = _mask_sql(sql)
    if re.search(r"\bANALYZE\b", masked, re.IGNORECASE):
        raise ValueError("诊断禁止 EXPLAIN ANALYZE")

    def strip_comments(value: str) -> str:
        """只移除语句前的完整注释，不改变字符串字面量中的内容。"""
        value = value.lstrip()
        while value.startswith(("/*", "--")):
            if value.startswith("/*"):
                value = value[value.index("*/") + 2:].lstrip()
            else:
                value = value.partition("\n")[2].lstrip()
        return value

    statement = strip_comments(sql)
    prefix = re.match(r"(?is)^EXPLAIN\b\s*(?:\([^()]*\)\s*)?", statement)
    if prefix:
        statement = strip_comments(statement[prefix.end():])
        statement = re.sub(r"(?is)^VERBOSE\b\s*", "", statement)
    if not re.match(r"(?is)^(SELECT|WITH)\b", statement):
        raise ValueError("执行计划探针只接受 SELECT/WITH 查询")
    reason = validate_readonly_sql(statement)
    if reason:
        raise ValueError(reason)
    return "EXPLAIN (FORMAT JSON) " + statement


async def explain_sql(sql: str, *, pg_dsn: str) -> str:
    """真实 PG 连接先 SET TRANSACTION READ ONLY，再执行纯计划 JSON 查询。"""
    statement = _explain_statement(sql)
    if not pg_dsn:
        raise ValueError("PG_DSN 未配置，无法执行真实计划探针")
    async with await AsyncConnection.connect(pg_dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL statement_timeout = '5s'")
            cursor = await conn.execute(statement)
            row = await cursor.fetchone()
            if row is None:
                raise RuntimeError("EXPLAIN 没有返回计划")
    return json.dumps({"plan": row[0], "read_only": True, "analyze": False}, ensure_ascii=False, default=str)


async def inspect_pg_indexes(table_name: str, *, pg_dsn: str, schema: str = "public") -> str:
    """通过参数绑定查询真实索引及表扫描统计；表名和 schema 从严限制。"""
    if any(not isinstance(value, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", value) is None for value in (table_name, schema)):
        raise ValueError("table_name/schema 必须为合法简单标识符")
    if not pg_dsn:
        raise ValueError("PG_DSN 未配置，无法查询真实索引")
    async with await AsyncConnection.connect(pg_dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL statement_timeout = '5s'")
            cursor = await conn.execute(
                "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname=%s AND tablename=%s ORDER BY indexname", (schema, table_name),
            )
            indexes = await cursor.fetchall()
            cursor = await conn.execute(
                "SELECT seq_scan, idx_scan, n_live_tup FROM pg_stat_user_tables WHERE schemaname=%s AND relname=%s", (schema, table_name),
            )
            stats = await cursor.fetchone()
    return json.dumps({"schema": schema, "table_name": table_name,
                       "indexes": [{"name": row[0], "definition": row[1]} for row in indexes],
                       "statistics": dict(zip(("seq_scan", "idx_scan", "n_live_tup"), stats, strict=True)) if stats else None}, ensure_ascii=False)


async def inspect_redis_stream(stream_key: str, *, redis_url: str, group: str | None = None) -> str:
    """只执行 TYPE/XLEN/XINFO GROUPS/XPENDING，返回 PEL 数量及有界 idle 样本。"""
    if not isinstance(stream_key, str) or not stream_key.strip() or "\x00" in stream_key:
        raise ValueError("stream_key 必须为非空字符串")
    if group is not None and (not isinstance(group, str) or not group.strip()):
        raise ValueError("group 必须为非空字符串")
    if not redis_url:
        raise ValueError("REDIS_URL 未配置，无法执行真实 Stream 探针")
    client = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5)
    try:
        kind = await client.type(stream_key)
        if kind == "none":
            raise FileNotFoundError("Redis Stream key 不存在")
        if kind != "stream":
            raise ValueError("目标键不是 Redis Stream")
        length = await client.xlen(stream_key)
        groups = await client.xinfo_groups(stream_key)
        selected = [group] if group is not None else [item["name"] for item in groups]
        pending: dict[str, Any] = {}
        for name in selected:
            pending[name] = {"summary": await client.xpending(stream_key, name),
                             "entries": await client.xpending_range(stream_key, name, min="-", max="+", count=20)}
        return json.dumps({"stream_key": stream_key, "type": kind, "length": length, "groups": groups, "pending": pending}, ensure_ascii=False)
    finally:
        await client.aclose()


def search_code_symbol(symbol: str, *, workspace_root: Path, path: str = ".", max_matches: int = 30) -> str:
    """沙箱内按精确标识符/注解定位源码行，跳过凭据、生成目录和非源码文件。"""
    if not isinstance(symbol, str) or re.fullmatch(r"@?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", symbol) is None:
        raise ValueError("symbol 必须为精确标识符或注解名")
    if type(max_matches) is not int or not 1 <= max_matches <= 1000:
        raise ValueError("max_matches 必须为 1..1000 的整数")
    workspace = workspace_root.resolve()
    reason = validate_workspace_path(path, workspace)
    if reason:
        raise PermissionError(reason)
    target = (workspace / path).resolve()
    if not target.exists():
        raise FileNotFoundError(path)
    pattern = re.compile(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)")
    matches: list[str] = []
    for file in _files_under(target, workspace):
        if file.suffix.casefold() not in {".py", ".java", ".kt", ".go", ".js", ".ts", ".tsx", ".cpp", ".c", ".h", ".rs"}:
            continue
        with file.open(encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                if pattern.search(line):
                    matches.append(f"{file.relative_to(workspace).as_posix()}:{line_number}: {line.rstrip()}")
                    if len(matches) >= max_matches:
                        return "\n".join(matches)
    return "\n".join(matches) or "未找到该精确源码符号；不能据此推断相关功能不存在。"
