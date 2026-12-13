"""M0 白盒冒烟：offline 无网络；integration 只访问 .env 指向的真实服务。"""

import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from openai import APIStatusError
from pgvector import Vector
from pydantic import ValidationError
import pytest

from codesentinel.config import Settings, get_settings
from codesentinel.db.postgres import check_pg_health, init_db_schema, open_postgres_pool
from codesentinel.db.redis_client import (
    add_and_check_token_budget,
    check_redis_health,
    open_redis_client,
    token_budget_key,
)
from codesentinel.llm.client import DeepSeekChatClient, PromptTooLongError
from codesentinel.llm.embedding import DualModeEmbeddingClient


# pytest 创建异步测试循环之前必须显式选择 Windows Selector 策略。
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _audit(event: str, **fields: object) -> None:
    """仅打印可核验指标，不记录连接串、密钥或用户提示词。"""
    print(json.dumps({"event": event, **fields}, ensure_ascii=False))


def _require_setting(value: str, name: str) -> None:
    """只跳过未配置/模板值；真实地址的连接、权限或响应错误必须令测试失败。"""
    if (
        not value
        or value in {"sk-your-deepseek-api-key", "sk-optional-siliconflow-key"}
        or "192.168.x.x" in value
    ):
        pytest.skip(f"尚未在 .env 配置真实 {name}")


@pytest.mark.offline
def test_settings_loads_dotenv_and_runtime_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """实际读取 UTF-8 .env，验证类型、单例、目录与密钥脱敏；不继承机器配置。"""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "LLM_API_KEY=offline-secret\n"
        "EMBEDDING_PROVIDER=local_fastembed\n"
        "EMBEDDING_DIM=1024\n"
        "RUNTIME_DIR=归档\n"
        "UNKNOWN_FUTURE_OPTION=ignored\n",
        encoding="utf-8",
    )
    get_settings.cache_clear()
    try:
        config = get_settings()
        assert config is get_settings()
        assert config.embedding_dim == 1024
        assert config.embedding_provider == "local_fastembed"
        assert config.llm_api_key.get_secret_value() == "offline-secret"
        assert "offline-secret" not in repr(config)
        for name in (".task_outputs", ".transcripts", ".journals"):
            assert (config.runtime_dir / name).is_dir()
        config.ensure_runtime_dirs()
    finally:
        get_settings.cache_clear()


@pytest.mark.offline
def test_settings_rejects_non_schema_dimension(tmp_path: Path) -> None:
    """阻断向量维度与固定 PG DDL 不一致的配置，避免等到入库才失败。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=768, runtime_dir=tmp_path)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (400, "maximum context length is 8192", True),
        (400, "prompt_too_long", True),
        (400, "context_length_exceeded", True),
        (400, "requested 9000 tokens exceeds limit of 8192", True),
        (400, "max_tokens must be a positive integer", False),
        (400, "invalid tokens parameter", False),
        (401, "maximum context length", False),
        (429, "too many tokens", False),
    ],
)
def test_prompt_too_long_error_mapping(
    status: int, message: str, expected: bool
) -> None:
    """构造真实 SDK 异常对象测试纯分类逻辑；不使用 Fake LLM 或发起请求。"""
    response = httpx.Response(
        status,
        request=httpx.Request("POST", "https://example.invalid/chat/completions"),
    )
    error = APIStatusError(message, response=response, body={"message": message})
    mapped = PromptTooLongError.from_api_error(error)
    assert isinstance(mapped, PromptTooLongError) is expected


@pytest.mark.offline
@pytest.mark.parametrize("provider", ["local_hash_or_fastembed", "local_fastembed"])
async def test_local_embedding_modes(
    provider: Literal["local_hash_or_fastembed", "local_fastembed"], tmp_path: Path
) -> None:
    """两个本地枚举均无需 Key/下载；中文、英文、重复文本与空串均有单位向量。"""
    config = Settings(
        _env_file=None,
        embedding_provider=provider,
        embedding_api_key="",
        runtime_dir=tmp_path,
    )
    texts = ["Redis Stream XPENDING", "Redis Stream XPENDING", "慢 SQL 执行计划", "", " \t\n"]
    async with DualModeEmbeddingClient(config) as client:
        assert await client.embed_texts([]) == []
        vectors = await client.embed_texts(texts)
        assert vectors == await client.embed_texts(texts)
    assert len(vectors) == len(texts)
    assert vectors[0] == vectors[1]
    assert vectors[0] != vectors[2]
    for vector in vectors:
        assert len(vector) == 1024
        assert all(isinstance(value, float) and math.isfinite(value) for value in vector)
        assert math.hypot(*vector) == pytest.approx(1.0, abs=1e-12)
    _audit("offline.embedding_ready", provider=provider, count=len(vectors), dimensions=1024)


@pytest.mark.offline
def test_hash_vectors_survive_python_hash_seed(tmp_path: Path) -> None:
    """启动两个真实 Python 进程，证明哈希向量不依赖随机进程盐。"""
    source_root = Path(__file__).resolve().parents[1] / "src"
    script = (
        "import hashlib,json; "
        "from codesentinel.config import Settings; "
        "from codesentinel.llm.embedding import DualModeEmbeddingClient; "
        "client=DualModeEmbeddingClient(Settings(_env_file=None,"
        "embedding_provider='local_hash_or_fastembed')); "
        "data=json.dumps(client._hash_text('Redis 慢查询 XPENDING')); "
        "print(hashlib.sha256(data.encode()).hexdigest())"
    )
    fingerprints: list[str] = []
    for seed in ("11", "97"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = seed
        environment["PYTHONPATH"] = str(source_root)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        fingerprints.append(completed.stdout.strip())
    assert len(fingerprints[0]) == 64
    assert fingerprints[0] == fingerprints[1]


@pytest.mark.offline
@pytest.mark.parametrize(
    "vector",
    [[1.0] * 1023, [0.0] * 1024, [math.nan] * 1024, [math.inf] * 1024],
    ids=["wrong_dimension", "zero_norm", "nan", "infinity"],
)
def test_embedding_rejects_invalid_cloud_vectors(vector: list[float], tmp_path: Path) -> None:
    """共用校验器必须拒绝错维和非法数值，避免污染 pgvector 索引。"""
    client = DualModeEmbeddingClient(Settings(
        _env_file=None, embedding_provider="local_hash_or_fastembed", runtime_dir=tmp_path
    ))
    with pytest.raises(ValueError):
        client._normalise_vector(vector)


@pytest.mark.offline
@pytest.mark.parametrize("dimension", [384, 2048])
def test_local_vector_alignment(dimension: int, tmp_path: Path) -> None:
    """本地模型补零/截断后必须再次归一化，保证余弦距离可用。"""
    client = DualModeEmbeddingClient(Settings(
        _env_file=None, embedding_provider="local_fastembed", runtime_dir=tmp_path
    ))
    vector = client._normalise_vector([2.0] * dimension, align_local=True)
    assert len(vector) == 1024
    assert math.hypot(*vector) == pytest.approx(1.0, abs=1e-12)
    if dimension < 1024:
        assert vector[dimension:] == [0.0] * (1024 - dimension)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("session_id", "delta", "budget"), [("", 1, 10), ("s", -1, 10), ("s", 1, -1)]
)
async def test_budget_rejects_invalid_inputs(
    session_id: str, delta: int, budget: int
) -> None:
    """非法输入应在连接 Redis 之前被拒绝，防止负增量绕过预算。"""
    with pytest.raises(ValueError):
        await add_and_check_token_budget(session_id, delta, budget)


@pytest.mark.offline
async def test_windows_async_loop_is_selector() -> None:
    """核验 pytest 实际创建的 Windows 循环，防止仅设置策略却仍使用 Proactor。"""
    if sys.platform == "win32":
        assert isinstance(asyncio.get_running_loop(), asyncio.SelectorEventLoop)


@pytest.mark.integration
async def test_postgres_pgvector_ready() -> None:
    """真实建表两次、检查索引，并事务回滚真实向量/全文检索样本，不留测试行。"""
    config = get_settings()
    _require_setting(config.pg_dsn.get_secret_value(), "PG_DSN")
    started = perf_counter()
    await init_db_schema(config)
    await init_db_schema(config)
    health = await check_pg_health(config)
    assert health["vector_ready"] is True
    doc_id = f"m0-smoke-{uuid4().hex}"
    text = "redis stream pending"
    # PG 试验固定使用本地模式，不额外依赖云端 Embedding Key。
    local_config = config.model_copy(update={"embedding_provider": "local_hash_or_fastembed"})
    async with DualModeEmbeddingClient(local_config) as embedding:
        vector = Vector((await embedding.embed_texts([text]))[0])
    tables = ["diagnostic_sessions", "knowledge_chunks", "workflow_runs", "session_trace_spans"]
    async with open_postgres_pool(config) as pool:
        async with pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = ANY(%s)",
                (tables,),
            )
            actual_tables = sorted(row[0] for row in await cursor.fetchall())
            assert actual_tables == sorted(tables)
            cursor = await connection.execute(
                "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema() "
                "AND indexname = ANY(%s)",
                (["idx_kb_component", "idx_kb_vec_hnsw", "idx_kb_tsv_gin", "idx_trace_session"],),
            )
            indexes = dict(await cursor.fetchall())
            assert len(indexes) == 4
            assert "USING hnsw" in indexes["idx_kb_vec_hnsw"]
            assert "vector_cosine_ops" in indexes["idx_kb_vec_hnsw"]
            assert "USING gin" in indexes["idx_kb_tsv_gin"]

            # force_rollback 在断言失败或成功时都清理本事务写入；绝不删除其他知识记录。
            async with connection.transaction(force_rollback=True):
                await connection.execute(
                    "INSERT INTO knowledge_chunks "
                    "(doc_id, component_tag, title, content, embedding, content_tsv) "
                    "VALUES (%s, %s, %s, %s, %s, to_tsvector('simple', %s))",
                    (doc_id, "redis", "M0 基础设施冒烟", text, vector, text),
                )
                cursor = await connection.execute(
                    "SELECT chunk_id, vector_dims(embedding), embedding <=> %s AS distance, "
                    "content_tsv @@ plainto_tsquery('simple', %s) "
                    "FROM knowledge_chunks WHERE doc_id = %s "
                    "ORDER BY embedding <=> %s LIMIT 1",
                    (vector, "pending", doc_id, vector),
                )
                row = await cursor.fetchone()
                assert row is not None
                assert row[1] == 1024
                assert float(row[2]) == pytest.approx(0.0, abs=1e-5)
                assert row[3] is True
                _audit(
                    "integration.pgvector_query",
                    chunk_id=row[0], dimensions=row[1], cosine_distance=float(row[2]),
                    tsvector_match=row[3],
                )
            cursor = await connection.execute(
                "SELECT count(*) FROM knowledge_chunks WHERE doc_id = %s", (doc_id,)
            )
            assert await cursor.fetchone() == (0,)
    _audit(
        "integration.postgres_ready", **health, tables=actual_tables,
        indexes=sorted(indexes), sample_cleaned=True,
        duration_ms=round((perf_counter() - started) * 1000, 2),
    )


@pytest.mark.integration
async def test_redis_budget_atomic() -> None:
    """真实 PING 与十二路并发 INCRBY，检查不丢计数、恰好达限与超限，并清理唯一键。"""
    config = get_settings()
    _require_setting(config.redis_url.get_secret_value(), "REDIS_URL")
    assert await check_redis_health(config)
    session_id = f"m0-smoke-{uuid4().hex}"
    async with open_redis_client(config) as client:
        try:
            results = await asyncio.gather(
                *(add_and_check_token_budget(session_id, 3, 30, client=client) for _ in range(12)),
                return_exceptions=True,
            )
            # 所有已发出的 Redis 请求均结束后再断言，避免清理键时还有请求在途。
            increments: list[tuple[int, bool]] = []
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                increments.append(result)
            assert sorted(total for total, _ in increments) == list(range(3, 37, 3))
            assert all(within is (total <= 30) for total, within in increments)
            assert (30, True) in increments
            assert (33, False) in increments
            total, within = await add_and_check_token_budget(session_id, 0, 30, client=client)
            assert (total, within) == (36, False)
            _audit(
                "integration.redis_budget_atomic", ping=True, concurrent_requests=12,
                totals=sorted(total for total, _ in increments),
                final_total=total, budget=30, within_budget=within,
            )
        finally:
            await client.delete(token_budget_key(session_id))


@pytest.mark.integration
async def test_deepseek_chat_ping() -> None:
    """仅在配置真实 Key 时请求 DeepSeek；必须有真实文本、服务端 Token 用量和耗时。"""
    config = get_settings()
    _require_setting(config.llm_api_key.get_secret_value(), "LLM_API_KEY")
    started = perf_counter()
    async with DeepSeekChatClient(config) as client:
        result = await client.chat_with_tools(
            [{"role": "user", "content": "ping，请仅回复 pong"}],
            max_tokens=16,
        )
    text = result["assistant"]["content"]
    usage = result["usage"]
    assert isinstance(text, str) and text.strip()
    assert result["finish_reason"] == "stop"
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    _audit(
        "integration.deepseek_ping", model=config.llm_model,
        duration_ms=round((perf_counter() - started) * 1000, 2),
        finish_reason=result["finish_reason"], **usage,
    )
