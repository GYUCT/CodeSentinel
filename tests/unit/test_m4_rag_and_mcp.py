"""M4 白盒测试：真实切块/检索/文件/Git/图/MCP 协议，仅替换网络与模型边界。"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import httpx
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
import pytest

from codesentinel.config import Settings
from codesentinel.graph.mvp_graph import MvpDiagnosticGraph
from codesentinel.harness.compactor import ContextCompactor, validate_message_pairing
from codesentinel.harness.protocol import DEFAULT_L1_IMMUTABLE_BOUNDARY, ToolEnvelope
from codesentinel.llm.client import ChatResult, PromptTooLongError
from codesentinel.llm.embedding import DualModeEmbeddingClient
from codesentinel.mcp import backend_diag
from codesentinel.mcp.backend_diag import explain_sql, inspect_pg_indexes, inspect_redis_stream, search_code_symbol
from codesentinel.mcp.registry import McpToolRegistry, McpToolSpec, build_backend_diag_registry
from codesentinel.rag.chunker import KnowledgeChunk, build_searchable_lexemes, chunk_markdown_document, load_knowledge_directory
from codesentinel.rag.reranker import HybridReranker, RankedChunk
import codesentinel.rag.reranker as rerank_module
from codesentinel.rag.retriever import CorrectiveRagPipeline, InMemoryHybridStore, PostgresHybridStore, reciprocal_rank_fusion
import codesentinel.rag.retriever as retriever_module

pytestmark = pytest.mark.offline
ROOT = Path(__file__).resolve().parents[2]
HEADER = "---\ndoc_id: test_doc\ncomponent_tag: redis\nerror_signature: QD-STREAM-4092\ntitle: 排障手册\n---\n"


def _settings(tmp_path: Path, **values: Any) -> Settings:
    """显式覆盖外部提供者，测试不能继承 .env 发起网络请求。"""
    return Settings(_env_file=None, runtime_dir=tmp_path, rerank_provider="lexical_fallback", embedding_provider="local_hash_or_fastembed", **values)


def _vector(index: int = 0) -> list[float]:
    """标准 1024 维单位向量，便于对余弦排名作精确断言。"""
    return [float(position == index) for position in range(1024)]


class FakeEmbedding:
    """仅替换向量服务边界，实际召回、融合与精排仍使用生产算法。"""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """返回固定合法向量，用于测试错误码全文路弥补向量路短板。"""
        return [_vector() for _ in texts]


def _chunk(doc_id: str = "target", content: str = "QD-STREAM-4092 历史根因证据 XPENDING XACK 堆积", signature: str = "QD-STREAM-4092") -> KnowledgeChunk:
    """创建检索算法输入，元数据包含可追溯来源与行号。"""
    return KnowledgeChunk(doc_id, "redis", signature, "Redis Stream 历史案例", content,
                          {"source_path": "manual.md", "start_line": 7, "chunk_index": 0})


async def _pipeline(tmp_path: Path, *, threshold: float = .35, max_retries: int = 1) -> CorrectiveRagPipeline:
    """建立真实内存存储和本地精排的最小知识管线。"""
    store = InMemoryHybridStore()
    await store.upsert_chunks([_chunk()], [_vector()])
    return CorrectiveRagPipeline(store, FakeEmbedding(), HybridReranker(_settings(tmp_path)),
                                 corrective_threshold=threshold, max_retries=max_retries, transcripts_dir=tmp_path / ".transcripts")


def _reply(text: str = "完成", calls: list[dict[str, Any]] | None = None) -> ChatResult:
    """生成符合 M0 签名的脚本化模型响应。"""
    return {"assistant": {"role": "assistant", "content": text, "tool_calls": calls or []},
            "finish_reason": "tool_calls" if calls else "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}


def _call(name: str, args: dict[str, Any], call_id: str = "m4-call") -> dict[str, Any]:
    """保留原始调用 ID，工具执行完全走实际 HookBus 和 ToolEnvelope。"""
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class FakeClient:
    """有序模型边界，保存发给模型的独立快照以验证 L1 与工具配对。"""

    def __init__(self, replies: list[ChatResult | Exception]) -> None:
        """复制响应队列，额外调用会直接暴露未受控重试。"""
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []
        self.options: list[dict[str, Any]] = []

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096, response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """验证每次模型请求配对合法，再返回预设模型响应。"""
        validate_message_pairing(messages)
        self.requests.append(deepcopy(messages))
        self.options.append({"tools": tools, "temperature": temperature, "max_tokens": max_tokens})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return deepcopy(reply)


def test_chunker_frontmatter_semantic_headings_and_lines() -> None:
    """标题优先分块，来源行号和所有元数据均对应原始 Markdown。"""
    chunks = chunk_markdown_document(HEADER + "## 根因\n真实证据。\n### 核验\nXPENDING\n", source_path="kb/a.md")
    assert len(chunks) == 2
    assert chunks[0].doc_id == "test_doc" and chunks[0].component_tag == "redis"
    assert chunks[0].metadata["start_line"] == 7 and chunks[1].metadata["heading"] == "核验"
    assert chunks[0].metadata["source_path"] == "kb/a.md"
    assert "根因" in chunks[0].content and "核验" not in chunks[0].content


def test_chunker_long_window_overlap_and_atomic_fence() -> None:
    """单行长文本重叠不丢字；超长围栏宁可超软限也不切开。"""
    text = "".join(str(index % 10) for index in range(400))
    chunks = chunk_markdown_document(HEADER + text, max_chars=100, overlap_chars=17)
    assert len(chunks) > 1 and all(len(chunk.content) <= 100 for chunk in chunks)
    for first, second in zip(chunks, chunks[1:]):
        assert first.content[-17:] == second.content[:17]
    fenced = "````python\n## 不是标题\n```\n" + "value = 1\n" * 30 + "````\n"
    chunks = chunk_markdown_document(HEADER + "## 方法\n说明\n" + fenced + "结尾\n", max_chars=100, overlap_chars=17)
    code = [chunk for chunk in chunks if chunk.content.startswith("````")]
    assert len(code) == 1 and code[0].content == fenced and code[0].metadata["oversize_fence"]
    assert all(chunk.metadata["heading"] == "方法" for chunk in chunks)


@pytest.mark.parametrize("raw", ["no metadata", "---\nmissing", "---\ndoc_id: 12\n---\nbody", HEADER + "```\nunclosed"])
def test_chunker_rejects_malformed_documents(raw: str) -> None:
    """元数据和围栏错误不得静默丢弃，须明确拒绝入库。"""
    with pytest.raises(ValueError):
        chunk_markdown_document(raw)


@pytest.mark.parametrize("maximum,overlap", [(0, 0), (100, 100), (100, -1), (True, 0), (100, 1.5)])
def test_chunker_rejects_invalid_window(maximum: Any, overlap: Any) -> None:
    """非法窗口配置不能触发死循环或无重叠裁切。"""
    with pytest.raises(ValueError):
        chunk_markdown_document(HEADER + "body", max_chars=maximum, overlap_chars=overlap)


def test_lexemes_error_code_split_and_chinese_bigrams() -> None:
    """精确码、子词和中文二元词共存，可供 PG simple 配置索引。"""
    terms = build_searchable_lexemes("消费者积压", error_signature="QD-STREAM-4092", title="排障指南").split()
    assert {"QD-STREAM-4092", "qd-stream-4092", "qd", "stream", "4092", "消费", "费者", "者积", "积压"} <= set(terms)
    assert terms == build_searchable_lexemes("消费者积压", error_signature="QD-STREAM-4092", title="排障指南").split()


def test_five_real_knowledge_documents_and_duplicate_ids(tmp_path: Path) -> None:
    """加载真实五篇完整语料，重复 doc_id 不能覆盖另一来源。"""
    chunks = load_knowledge_directory(ROOT / "knowledge_base")
    assert len({chunk.doc_id for chunk in chunks}) == 22
    redis = "".join(chunk.content for chunk in chunks if chunk.error_signature == "QD-STREAM-4092")
    assert all(word in redis for word in ("历史根因证据", "Broker", "XACK", "XPENDING", "XAUTOCLAIM", "教学靶场"))
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(HEADER + "正文", encoding="utf-8")
    with pytest.raises(ValueError, match="doc_id"):
        load_knowledge_directory(tmp_path)


def test_rrf_exact_formula_single_sided_tie_and_weights() -> None:
    """标准 k=60 公式双路相加，缺失路贡献零，同分稳定按 ID 排序。"""
    rows = reciprocal_rank_fusion({1: 1, 2: 2}, {1: 2, 3: 1})
    values = dict(rows)
    assert values[1] == pytest.approx(1 / 61 + 1 / 62)
    assert values[2] == pytest.approx(1 / 62) and values[3] == pytest.approx(1 / 61)
    assert rows[0][0] == 1
    assert reciprocal_rank_fusion({2: 1}, {1: 1}) == [(1, 1 / 61), (2, 1 / 61)]
    assert dict(reciprocal_rank_fusion({1: 1}, {}, w_vec=2))[1] == pytest.approx(2 / 61)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": True}, {"w_vec": -1}, {"w_fts": math.nan}, {"w_vec": math.inf}, {"w_vec": True}])
def test_rrf_rejects_invalid_parameters(kwargs: dict[str, Any]) -> None:
    """拒绝负值、非有限权重与布尔阈值。"""
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({1: 1}, {}, **kwargs)


@pytest.mark.parametrize("rank", [0, -1, True, 1.5])
def test_rrf_rejects_invalid_rank(rank: Any) -> None:
    """排名只能是从一开始的整数。"""
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({1: rank}, {})


async def test_memory_store_real_cosine_fts_filter_and_atomic_upsert() -> None:
    """两路运行实际算法，错误向量不能破坏原有存储，空写入不清库。"""
    store = InMemoryHybridStore()
    a = _chunk()
    b = replace(_chunk("unrelated", "PostgreSQL VACUUM", "55P03"), component_tag="concurrency")
    await store.upsert_chunks([a, b], [_vector(1), _vector(0)])
    assert (await store.search("anything", _vector(), mode="vector"))[0].chunk.doc_id == "unrelated"
    assert (await store.search("QD-STREAM-4092", [], mode="fts"))[0].chunk.doc_id == "target"
    assert all(item.chunk.doc_id == "target" for item in await store.search("QD-STREAM-4092", _vector(), component_tag="redis"))
    assert await store.upsert_chunks([], []) == 0
    with pytest.raises(ValueError):
        await store.upsert_chunks([a], [[1.0]])
    assert (await store.search("55P03", [], mode="fts"))[0].chunk.doc_id == "unrelated"
    await store.upsert_chunks([replace(a, content="changed")], [_vector(1)])
    assert len(store._rows) == 2
    hits = await store.search("QD-STREAM-4092", [], mode="fts")
    hits[0].chunk.metadata["external"] = True
    assert "external" not in (await store.search("QD-STREAM-4092", [], mode="fts"))[0].chunk.metadata


@pytest.mark.parametrize("mode,k", [("invalid", 15), ("hybrid", 0), ("fts", True), ("vector", 1001)])
async def test_store_rejects_invalid_search(mode: Any, k: Any) -> None:
    """查询模式及候选数必须合法，不用隐式回退掩盖配置错误。"""
    with pytest.raises(ValueError):
        await InMemoryHybridStore().search("query", _vector(), mode=mode, candidate_k=k)


async def test_hybrid_recovers_vector_and_fts_shortcomings(tmp_path: Path) -> None:
    """构造可解释的两路短板，融合后本地精排利用精确错误码/语义词素恢复目标。"""
    store = InMemoryHybridStore()
    target = _chunk()
    distractors = [_chunk(f"noise{index}", "unrelated", f"OTHER-{index}") for index in range(4)]
    await store.upsert_chunks([*distractors, target], [*[_vector() for _ in distractors], _vector(1)])
    vector_hits = await store.search("QD-STREAM-4092", _vector(), mode="vector", candidate_k=15)
    assert "target" not in [item.chunk.doc_id for item in vector_hits[:3]]
    pipeline = CorrectiveRagPipeline(store, FakeEmbedding(), HybridReranker(_settings(tmp_path)), transcripts_dir=tmp_path / "traces")
    hits, _ = await pipeline.run_once("QD-STREAM-4092")
    assert hits[0].chunk.doc_id == "target"
    # 单路全文没有共享词时确实无候选；向量仍能召回，不能伪造全文命中。
    assert await store.search("zxqv_unseen", [], mode="fts") == []
    hybrid = await store.search("zxqv_unseen", _vector(1), mode="hybrid")
    assert hybrid[0].chunk.doc_id == "target" and hybrid[0].fts_rank is None


async def test_local_rerank_exact_bonus_tie_stability_and_unknown(tmp_path: Path) -> None:
    """精排分数有限、精确码优先，重复执行与同分顺序确定。"""
    reranker = HybridReranker(_settings(tmp_path))
    candidates = [RankedChunk(_chunk(), index, 1, 1, .03, 0) for index in (2, 1)]
    result = await reranker.rerank("QD-STREAM-4092", candidates)
    assert [item.chunk_id for item in result] == [1, 2]
    assert .55 < result[0].rerank_score <= 1
    assert result == await reranker.rerank("QD-STREAM-4092", candidates)
    assert (await reranker.rerank("zxqvunknown9876", candidates))[0].rerank_score < .35


@pytest.mark.parametrize("query,exact", [
    ("QD-STREAM-4092", True), ("告警(qd-stream-4092)。", True),
    ("QD-STREAM-40920", False), ("XQD-STREAM-4092", False),
    ("QD-STREAM-4092_RETRY", False), ("PRE-QD-STREAM-4092", False),
])
async def test_error_signature_boundaries_in_rerank_and_memory_store(tmp_path: Path, query: str, exact: bool) -> None:
    """相邻字母数字/下划线/连字符不算完整错误码，两处精确加分遵守同一边界。"""
    signature = "QD-STREAM-4092"
    chunk = KnowledgeChunk("original", "redis", signature, "unrelated", "unrelated", {})
    # 完整查询词素文档在 BM25 下更相关；仅合法精确码的十分快奖可使原文档排第一。
    lexical = KnowledgeChunk("lexical", "redis", "OTHER", "unrelated", query, {})
    store = InMemoryHybridStore()
    await store.upsert_chunks([chunk, lexical], [_vector(), _vector()])
    hits = await store.search(query, [], mode="fts")
    assert hits[0].chunk.doc_id == ("original" if exact else "lexical")
    reranker = HybridReranker(_settings(tmp_path))
    result = await reranker.rerank(query, [RankedChunk(chunk, 1, 1, None, .03, 0)])
    # 由实际词素重叠计算普通分；前缀误匹配不得多拿 .55 精确奖励。
    terms = set(build_searchable_lexemes(query).casefold().split())
    document = set(build_searchable_lexemes(chunk.content, title=chunk.title, error_signature=signature).casefold().split())
    coverage = len(terms & document) / len(terms)
    jaccard = len(terms & document) / len(terms | document)
    expected = (.55 + .32 * coverage + .08 * jaccard if exact else .72 * coverage + .23 * jaccard) + .05
    assert result[0].rerank_score == pytest.approx(expected)


async def test_empty_error_signature_gets_no_exact_bonus(tmp_path: Path) -> None:
    """空错误码既不凭空产生全文命中，也不让无关向量候选达到高置信阈值。"""
    chunk = KnowledgeChunk("empty_signature", "misc", "", "gardening", "roses", {})
    store = InMemoryHybridStore()
    await store.upsert_chunks([chunk], [_vector()])
    assert await store.search("QD-UNKNOWN-9999", [], mode="fts") == []
    reranker = HybridReranker(_settings(tmp_path))
    result = await reranker.rerank("QD-UNKNOWN-9999", [RankedChunk(chunk, 1, 1, None, .03, 0)])
    assert result[0].rerank_score == pytest.approx(.05)
    assert result[0].rerank_score < .35


async def test_error_signature_regex_metacharacters_are_literal(tmp_path: Path) -> None:
    """含点号的异常签名按原文匹配，不把点号解释成正则通配符。"""
    chunk = KnowledgeChunk("literal", "misc", "ERR.42", "unrelated", "unrelated", {})
    store = InMemoryHybridStore()
    await store.upsert_chunks([chunk], [_vector()])
    assert await store.search("ERRX42", [], mode="fts") == []
    reranker = HybridReranker(_settings(tmp_path))
    candidate = RankedChunk(chunk, 1, 1, None, .03, 0)
    assert (await reranker.rerank("ERRX42", [candidate]))[0].rerank_score == pytest.approx(.05)
    assert (await reranker.rerank("err.42", [candidate]))[0].rerank_score > .55


@pytest.mark.parametrize("invalid", [False, True])
async def test_cloud_rerank_or_fallback_records_actual_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: bool) -> None:
    """模拟 HTTP 边界而非算法；异常/非法索引必须留失败 Trace 并降级。"""
    calls: list[dict[str, Any]] = []

    class Client:
        """替换唯一外部网络边界，检查请求格式与服务端返回校验。"""

        def __init__(self, **kwargs: Any) -> None:
            """接受真实 HTTP 客户端的超时参数。"""
            pass

        async def __aenter__(self) -> Any:
            """进入受控 HTTP 生命周期。"""
            return self

        async def __aexit__(self, *args: Any) -> None:
            """关闭测试边界。"""
            return None

        async def post(self, url: str, **kwargs: Any) -> Any:
            """仅返回云端协议响应，不替换本地精排算法。"""
            calls.append({"url": url, **kwargs})
            return httpx.Response(200, json={"results": [{"index": 10 if invalid else 0, "relevance_score": .95}]},
                                  request=httpx.Request("POST", url))

    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", Client)
    settings = Settings(_env_file=None, runtime_dir=tmp_path, rerank_provider="openai_compatible", rerank_api_key="test-secret-key")
    reranker = HybridReranker(settings)
    result = await reranker.rerank("QD-STREAM-4092", [RankedChunk(_chunk(), 1, 1, 1, .03, 0)])
    assert result and calls[0]["url"].endswith("/rerank") and calls[0]["json"]["top_n"] == 1
    assert reranker.recorder.spans[-1].is_error == invalid
    assert "test-secret-key" not in reranker.recorder.transcript_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("status,body", [
    (200, {"results": [{"index": 0, "relevance_score": 1.2}]}),
    (200, {"results": [{"index": 7, "relevance_score": .9}]}),
    (200, "invalid json evidence"),
    (200, '{"results": [{"index": 0, "relevance_score": NaN}]}'),
    (500, {"error": {"code": "UPSTREAM_FAILED", "detail": "完整失败现场"}}),
    (500, "<html>upstream failed: raw evidence</html>"),
])
async def test_cloud_rerank_failure_persists_original_response_without_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, body: Any,
) -> None:
    """HTTP、JSON 解析与分数/索引失败均落盘原响应和状态，认证头不进入轨迹。"""
    secret = "test-rerank-private-key"

    def respond(request: httpx.Request) -> httpx.Response:
        """只替换 HTTP 传输，真实客户端负责状态校验和响应解码。"""
        assert request.headers["Authorization"] == f"Bearer {secret}"
        kwargs = {"text": body} if isinstance(body, str) else {"json": body}
        return httpx.Response(status, headers={"Authorization": f"Bearer {secret}"}, **kwargs)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(rerank_module.httpx, "AsyncClient", lambda **kwargs: client)
    settings = Settings(_env_file=None, runtime_dir=tmp_path, rerank_provider="openai_compatible",
                        rerank_api_key=secret, rerank_base_url="https://rerank.invalid/v1")
    reranker = HybridReranker(settings)
    candidate = RankedChunk(_chunk(), 1, 1, 1, .03, 0)
    expected = reranker._local("QD-STREAM-4092", [candidate])
    assert await reranker.rerank("QD-STREAM-4092", [candidate]) == expected
    span = reranker.recorder.spans[-1]
    assert span.is_error and span.detail["status_code"] == status
    assert span.detail["response"] == body
    assert span.detail["fallback"] == "lexical_fallback"
    raw = reranker.recorder.transcript_path.read_text(encoding="utf-8")
    saved = json.loads(raw.splitlines()[-1])
    assert saved["detail"]["response"] == body and saved["detail"]["status_code"] == status
    assert secret not in raw and "authorization" not in raw.casefold()


@pytest.mark.parametrize("retries,threshold,expected", [(1, .35, 0), (1, .9999, 1), (0, .9999, 0)])
async def test_crag_high_confidence_and_one_retry(tmp_path: Path, retries: int, threshold: float, expected: int) -> None:
    """高置信首检完成，低置信按开关最多重检一次并拒编。"""
    pipeline = await _pipeline(tmp_path, threshold=threshold, max_retries=retries)
    result = await pipeline.retrieve_with_correction("QD-STREAM-4092")
    assert result.rag_retries == expected and len(result.rewritten_queries) == expected + 1
    assert result.low_confidence == (threshold > .9)
    if result.low_confidence:
        assert "严禁凭记忆编造" in result.rendered_context
    else:
        assert "[KB:target" in result.rendered_context and "manual.md:7" in result.rendered_context
    assert sum(span.action_name == "run_once" for span in pipeline.recorder.spans) == expected + 1


@pytest.mark.parametrize("kwargs", [{"max_retries": 2}, {"max_retries": -1}, {"max_retries": True}, {"corrective_threshold": math.nan}, {"top_k": 0}, {"candidate_k": 0}, {"candidate_k": "15"}])
def test_crag_rejects_unbounded_or_invalid_config(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    """拒绝多轮自检与非法阈值，不能突破一次纠错硬锁。"""
    with pytest.raises(ValueError):
        CorrectiveRagPipeline(InMemoryHybridStore(), FakeEmbedding(), HybridReranker(_settings(tmp_path)), transcripts_dir=tmp_path / "traces", **kwargs)


@pytest.mark.parametrize("reply", [PromptTooLongError("rewrite too long"), _reply("只返回泛词"), _reply(calls=[_call("forbidden", {})])])
async def test_rewrite_preserves_all_error_codes_and_falls_back(tmp_path: Path, reply: ChatResult | Exception) -> None:
    """模型遗漏错误码仍拼回原问；超窗或返回工具调用则记录后使用领域扩展。"""
    pipeline = await _pipeline(tmp_path)
    client = FakeClient([reply])
    pipeline.llm_client = client
    query = "QD-STREAM-4092 与 PG_LOCK_TIMEOUT_55P03"
    rewritten = await pipeline.rewrite_query(query, attempt=1)
    assert "QD-STREAM-4092" in rewritten and "PG_LOCK_TIMEOUT_55P03" in rewritten
    assert client.options == [{"tools": None, "temperature": 0.0, "max_tokens": 256}]
    if isinstance(reply, Exception) or reply["assistant"].get("tool_calls"):
        assert pipeline.recorder.spans[-1].is_error and "XPENDING" in rewritten


class _Transaction:
    """记录显式事务的进入和退出，模拟连接边界以检查语句顺序。"""

    async def __aenter__(self) -> Any:
        """进入事务。"""
        return self

    async def __aexit__(self, *args: Any) -> None:
        """退出事务。"""
        return None


def _fake_pg(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[tuple[str, Any]]:
    """替换 PG 连接边界，实际校验/SQL 构造/只读事务代码仍完整执行。"""
    calls: list[tuple[str, Any]] = []

    class Connection(_Transaction):
        """模拟协议生命周期和游标读取，禁止测试意外访问真实数据库。"""

        @staticmethod
        async def connect(dsn: str, **kwargs: Any) -> Any:
            """记录连接以断言非法 SQL 在连接前就被拒绝。"""
            calls.append(("CONNECT", dsn))
            return Connection()

        def transaction(self) -> _Transaction:
            """显式进入只读或写入事务。"""
            return _Transaction()

        async def execute(self, sql: str, args: Any = None) -> Any:
            """捕获真实 SQL 与绑定参数。"""
            calls.append((sql, args))
            self.sql = sql
            return self

        async def fetchone(self) -> Any:
            """返回边界计划行或扫描统计。"""
            return ([{"Plan": {"Node Type": "Seq Scan"}}],) if self.sql.startswith("EXPLAIN") else (1, 2, 3)

        async def fetchall(self) -> list[Any]:
            """索引元数据与检索候选按当前查询分别返回。"""
            if "pg_indexes" in self.sql:
                return [("idx", "CREATE INDEX idx USING gin(content_tsv)")]
            return []

        def cursor(self) -> Any:
            """写入路径可使用异步游标生命周期。"""
            return self

        async def executemany(self, sql: str, rows: Any) -> None:
            """记录批量入库参数，检查 1024 维向量与词素真实传入。"""
            calls.append((sql, list(rows)))

    monkeypatch.setattr(module, "AsyncConnection", Connection)
    return calls


@pytest.mark.parametrize("sql", ["DELETE FROM t", "UPDATE t SET x=1", "SELECT * FROM t FOR UPDATE", "SELECT * FROM t FOR SHARE", "EXPLAIN ANALYZE SELECT 1", "EXPLAIN (ANALYZE FALSE) SELECT 1", "EXPLAIN ANALYZE DELETE FROM t", "SELECT 1; SELECT 2", "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x"])
async def test_explain_rejects_write_analyze_and_lock_before_connect(sql: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """禁写/锁/ANALYZE 必须在真实连接之前拒绝，不能依赖服务端碰运气。"""
    calls = _fake_pg(monkeypatch, backend_diag)
    with pytest.raises(ValueError):
        await explain_sql(sql, pg_dsn="offline")
    assert calls == []


@pytest.mark.parametrize("sql", ["SELECT 1", "EXPLAIN SELECT 1", "EXPLAIN (FORMAT TEXT) SELECT 1", "/* front */ EXPLAIN /* inner */ SELECT 'ANALYZE'"])
async def test_explain_readonly_transaction_precedes_uniform_json(sql: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """合法 SQL 必须先只读事务再计划，统一 FORMAT JSON 而不执行原始查询。"""
    calls = _fake_pg(monkeypatch, backend_diag)
    result = json.loads(await explain_sql(sql, pg_dsn="offline"))
    statements = [call[0] for call in calls]
    assert statements[1] == "SET TRANSACTION READ ONLY"
    assert statements[-1].startswith("EXPLAIN (FORMAT JSON) SELECT")
    assert result["read_only"] and result["analyze"] is False


@pytest.mark.parametrize("table,schema", [("t; DROP TABLE x", "public"), ("valid", "bad.name"), ("x" * 64, "public"), ("", "public")])
async def test_indexes_reject_injected_identifiers(table: str, schema: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """表名与 schema 注入在连库前拒绝。"""
    calls = _fake_pg(monkeypatch, backend_diag)
    with pytest.raises(ValueError):
        await inspect_pg_indexes(table, pg_dsn="offline", schema=schema)
    assert calls == []


async def test_indexes_and_pg_store_queries_are_bound_and_readonly(monkeypatch: pytest.MonkeyPatch) -> None:
    """索引、统计、向量路和词素路均参数绑定；upsert 为独立显式写事务。"""
    calls = _fake_pg(monkeypatch, backend_diag)
    result = json.loads(await inspect_pg_indexes("knowledge_chunks", pg_dsn="offline"))
    assert result["statistics"] == {"seq_scan": 1, "idx_scan": 2, "n_live_tup": 3}
    assert all(args == ("public", "knowledge_chunks") for sql, args in calls if sql.startswith("SELECT"))
    calls = _fake_pg(monkeypatch, retriever_module)
    store = PostgresHybridStore("offline")
    assert await store.upsert_chunks([_chunk()], [_vector()]) == 1
    insert = next((sql, rows) for sql, rows in calls if sql.startswith("INSERT"))
    assert "to_tsvector('simple'" in insert[0] and "QD-STREAM-4092" in insert[1][0][6]
    calls.clear()
    assert await store.search("QD-STREAM-4092 中文积压", _vector()) == []
    assert calls[1][0] == "SET TRANSACTION READ ONLY"
    assert any("embedding <=>" in sql for sql, _ in calls)
    assert any("plainto_tsquery" in sql and "ANY" in sql for sql, _ in calls)


async def test_redis_probe_only_reads_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟 Redis 网络边界，逐条确认生产探针没有 ACK/CLAIM/DEL 等写命令。"""
    commands: list[str] = []

    class Client:
        """只提供允许的命令，任何隐藏写调用都会直接失败。"""

        @staticmethod
        def from_url(url: str, **kwargs: Any) -> Any:
            """不连接网络，返回受控客户端。"""
            return Client()

        async def type(self, key: str) -> str:
            """返回 Stream 类型。"""
            commands.append("TYPE")
            return "stream"

        async def xlen(self, key: str) -> int:
            """返回真实协议中的长度类型。"""
            commands.append("XLEN")
            return 1

        async def xinfo_groups(self, key: str) -> list[dict[str, Any]]:
            """返回消费组元数据边界。"""
            commands.append("XINFO GROUPS")
            return [{"name": "group", "pending": 1}]

        async def xpending(self, key: str, group: str) -> dict[str, Any]:
            """返回 PEL 概况。"""
            commands.append("XPENDING")
            return {"pending": 1}

        async def xpending_range(self, key: str, group: str, **kwargs: Any) -> list[dict[str, Any]]:
            """返回有界 idle 样本。"""
            commands.append("XPENDING RANGE")
            assert kwargs["count"] == 20
            return [{"time_since_delivered": 100}]

        async def aclose(self) -> None:
            """确认连接在探针退出时关闭。"""
            commands.append("CLOSE")

    monkeypatch.setattr(backend_diag, "Redis", Client)
    result = json.loads(await inspect_redis_stream("stream", redis_url="offline"))
    assert result["pending"]["group"]["summary"]["pending"] == 1
    assert commands == ["TYPE", "XLEN", "XINFO GROUPS", "XPENDING", "XPENDING RANGE", "CLOSE"]


def test_symbol_search_real_sources_and_sandbox(tmp_path: Path) -> None:
    """真实文件检索定位类/注解，凭据、生成目录及相对越界均拒绝或跳过。"""
    (tmp_path / "real.java").write_text("class Real {\n@Transactional\nRLock lock;\n}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=RLock", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv/hidden.py").write_text("class RLock: pass", encoding="utf-8")
    assert search_code_symbol("@Transactional", workspace_root=tmp_path) == "real.java:2: @Transactional"
    result = search_code_symbol("RLock", workspace_root=tmp_path)
    assert "real.java:3" in result and "hidden" not in result and "SECRET" not in result
    for target in (".env", "../outside"):
        with pytest.raises(PermissionError):
            search_code_symbol("RLock", workspace_root=tmp_path, path=target)
    assert "compactor.py:" in search_code_symbol("ContextCompactor", workspace_root=ROOT, path="src")


async def test_registry_namespaces_duplicates_schema_copies_and_missing_configs(tmp_path: Path) -> None:
    """三个层级八个有限工具，命名规范、schema 隔离，未配置服务返回真实失败。"""
    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=tmp_path / "traces")
    schemas = registry.get_openai_tool_schemas()
    assert len(schemas) == 8 and all(item["function"]["name"].startswith("mcp__backend_diag__") for item in schemas)
    assert {spec.tier for spec in registry._specs.values()} == {"high_atomic", "mid_symbol", "low_fallback"}
    schemas[0]["function"]["parameters"]["extra"] = True
    assert "extra" not in registry.get_openai_tool_schemas()[0]["function"]["parameters"]
    spec = next(iter(registry._specs.values()))
    with pytest.raises(ValueError):
        registry.register(spec)
    for name in ("bash", "run_shell", "../evil"):
        with pytest.raises(ValueError):
            registry.register(replace(spec, tool_name=name))
    for name, args in (("explain_sql", {"sql": "SELECT 1"}), ("inspect_redis_stream", {"stream_key": "stream"})):
        result = await registry.execute("mcp__backend_diag__" + name, args, tool_call_id="original-id")
        assert result.code == "EXEC_ERROR" and "未配置" in result.error
    assert registry.recorder.spans[-1].detail["tool_message"]["tool_call_id"] == "original-id"


async def test_registry_kb_query_semantics_keeps_other_hooks_and_circuit(tmp_path: Path) -> None:
    """自然语言 query 可检索，危险额外 sql/command/path 仍受原守卫阻断。"""
    pipeline = await _pipeline(tmp_path)
    registry = build_backend_diag_registry(workspace_root=tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path / "traces")
    name = "mcp__backend_diag__search_knowledge_base"
    result = await registry.execute(name, {"query": "QD-STREAM-4092 历史根因"})
    assert result.ok and "历史根因证据" in result.data
    for extra in ({"sql": "DELETE FROM x"}, {"command": "rm -rf /"}, {"path": "../outside"}):
        assert (await registry.execute(name, {"query": "自然语言", **extra})).code == "SECURITY_BLOCKED"
    for attempt in range(3):
        result = await registry.execute("mcp__backend_diag__read_workspace_file", {"path": "missing.log"})
        assert result.code == ("CIRCUIT_OPEN" if attempt == 2 else "EXEC_ERROR")


async def test_low_confidence_query_echo_cannot_count_as_document_evidence(tmp_path: Path) -> None:
    """空检索不能靠回显“历史根因证据”通过旧评分器，请求词仅保存在 meta 中。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from eval.run_v01_baseline import score_result

    pipeline = CorrectiveRagPipeline(InMemoryHybridStore(), FakeEmbedding(), HybridReranker(_settings(tmp_path)), transcripts_dir=tmp_path / "traces")
    registry = build_backend_diag_registry(workspace_root=tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path / "traces")
    query = "QD-STREAM-4092 历史根因证据"
    client = FakeClient([_reply(calls=[_call("mcp__backend_diag__search_knowledge_base", {"query": query})]), _reply("没有检索到文档")])
    result = await MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / "traces", rag_pipeline=pipeline,
                                     extra_tool_handlers=registry.get_handlers(), extra_tool_schemas=registry.get_openai_tool_schemas()).arun(query)
    tool = next(ToolEnvelope.from_json(message["content"]) for message in result.state["messages"] if message["role"] == "tool")
    assert tool.ok and tool.meta["original_query"] == query
    assert "QD-STREAM-4092" not in tool.data and "历史根因证据" not in tool.data
    case = json.loads((ROOT / "eval/cases_v01.json").read_text(encoding="utf-8"))[4]
    scored = score_result(case, result)
    assert not scored["passed"] and len(scored["missing_evidence_keywords"]) == 2


async def test_fts_pipeline_does_not_call_embedding_service(tmp_path: Path) -> None:
    """全文单路不必生成查询向量，避免隐式调用云端向量服务。"""
    pipeline = await _pipeline(tmp_path)

    class ForbiddenEmbedding:
        """只用于断言单路隔离，调用即失败。"""

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            """全文查询不应进入此网络边界。"""
            raise AssertionError("fts unexpectedly requested an embedding")

    pipeline.embedding_client = ForbiddenEmbedding()
    hits, score = await pipeline.run_once("QD-STREAM-4092", mode="fts")
    assert hits[0].chunk.doc_id == "target" and score > .35


async def test_rag_failure_records_original_query_and_graph_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """存储失败保留 RAG 节点、原始目标和终态，不能吞错后编造低置信成功。"""
    pipeline = await _pipeline(tmp_path)

    async def fail(query: str, query_embedding: Any, **kwargs: Any) -> Any:
        """注入数据库边界断开故障，实际图的失败出口仍执行。"""
        raise ConnectionError("database offline")

    monkeypatch.setattr(pipeline.store, "search", fail)
    result = await MvpDiagnosticGraph(FakeClient([]), tmp_path, transcripts_dir=tmp_path / "traces", rag_pipeline=pipeline).arun("原始故障问题")
    assert result.status == "ERROR" and result.state["last_error"] == "ConnectionError"
    assert result.state["messages"][-1]["content"] == "原始故障问题"
    assert any(span.stage == "RAG" and span.is_error for span in result.trace_spans)
    assert pipeline.recorder.spans[-1].detail["query"] == "原始故障问题"


async def test_native_mcp_protocol_real_memory_transport(tmp_path: Path) -> None:
    """真正 MCP ClientSession 完成握手、list_tools 和 call_tool，结果经过原生协议序列化。"""
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    (tmp_path / "evidence.log").write_text("ERROR actual file\n", encoding="utf-8")
    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=tmp_path / "traces")
    server = registry.create_mcp_server()
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        task = asyncio.create_task(server.run(*server_streams, server.create_initialization_options()))
        try:
            async with ClientSession(*client_streams, read_timeout_seconds=5) as client:
                await client.initialize()
                assert len((await client.list_tools()).tools) == 8
                response = await client.call_tool("mcp__backend_diag__read_workspace_file", {"path": "evidence.log"})
                envelope = ToolEnvelope.from_json(response.content[0].text)
                assert envelope is not None and envelope.ok and "evidence.log:1: ERROR actual file" in envelope.data
                blocked = await client.call_tool("mcp__backend_diag__read_workspace_file", {"path": ".env"})
                assert ToolEnvelope.from_json(blocked.content[0].text).code == "SECURITY_BLOCKED"
                unknown = await client.call_tool("mcp__backend_diag__does_not_exist", {})
                assert ToolEnvelope.from_json(unknown.content[0].text).code == "NOT_FOUND"
                invalid = await client.call_tool("mcp__backend_diag__read_workspace_file", {})
                assert ToolEnvelope.from_json(invalid.content[0].text).code == "EXEC_ERROR"
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def test_native_mcp_clients_isolate_circuit_breaker_and_traces(tmp_path: Path) -> None:
    """同一原生 Server 的客户端 A 熔断后，B 可读恢复文件且各自落独立 Trace。"""
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    traces = tmp_path / "traces"
    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=traces)
    server = registry.create_mcp_server()
    tool_name = "mcp__backend_diag__read_workspace_file"

    @asynccontextmanager
    async def connect() -> AsyncIterator[ClientSession]:
        """为同一 Server 启动独立真实 MCP 内存连接，并确定性关闭客户端和服务协程。"""
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            task = asyncio.create_task(server.run(*server_streams, server.create_initialization_options()))
            try:
                async with ClientSession(*client_streams, read_timeout_seconds=5) as client:
                    await client.initialize()
                    yield client
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    async def read(client: ClientSession, path: str = "recover.log") -> ToolEnvelope:
        """实际请求经服务安全总线，解析原生协议返回的结构化信封。"""
        response = await client.call_tool(tool_name, {"path": path})
        envelope = ToolEnvelope.from_json(response.content[0].text)
        assert envelope is not None
        assert response.is_error == (not envelope.ok)
        return envelope

    async with connect() as first:
        assert [(await read(first)).code for _ in range(3)] == ["EXEC_ERROR", "EXEC_ERROR", "CIRCUIT_OPEN"]
        (tmp_path / "recover.log").write_text("recovered actual evidence\n", encoding="utf-8")
        async with connect() as second:
            recovered = await read(second)
            assert recovered.ok and "recover.log:1: recovered actual evidence" in recovered.data
            assert (await read(second, ".env")).code == "SECURITY_BLOCKED"
            # B 的成功不能替 A 清零失败；同会话调用必须仍然熔断。
            assert (await read(first)).code == "CIRCUIT_OPEN"
    records = [[json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
               for file in traces.glob("*.jsonl")]
    assert len(records) == 2 and sorted(map(len, records)) == [2, 4]
    session_ids = {record[0]["session_id"] for record in records}
    assert len(session_ids) == 2 and registry.recorder.session_id not in session_ids
    for trace in records:
        assert len({span["session_id"] for span in trace}) == 1
        codes = [span["detail"]["code"] for span in trace]
        assert codes == (["OK", "SECURITY_BLOCKED"] if len(trace) == 2 else
                         ["EXEC_ERROR", "EXEC_ERROR", "CIRCUIT_OPEN", "CIRCUIT_OPEN"])
        assert all(span["detail"]["tool_message"]["tool_call_id"] == span["detail"]["tool_call"]["id"] for span in trace)
    assert registry.recorder.spans == []


def test_registry_session_context_fallback_and_weak_lifetime(tmp_path: Path) -> None:
    """稳定会话键可复用、无会话安全回退；弱引用不会将已销毁客户端长期保留。"""
    import gc
    import weakref

    class Session:
        """模拟可弱引用的连接/旧版稳定会话对象。"""

    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=tmp_path / "traces")
    for context in (None, SimpleNamespace(), SimpleNamespace(session=None), SimpleNamespace(session=object())):
        assert registry._session_for(context) is registry._default_session
    session = Session()
    stable = registry._session_for(SimpleNamespace(session=session))
    assert registry._session_for(SimpleNamespace(session=session)) is stable
    assert stable is not registry._default_session
    # 当前 SDK 的每请求代理不同，但底层连接不变，因此必须复用同一会话状态。
    for _ in range(2):
        assert registry._session_for(SimpleNamespace(session=SimpleNamespace(_connection=session))) is stable
    reference = weakref.ref(session)
    del session
    gc.collect()
    assert reference() is None and len(registry._sessions) == 0


async def test_legacy_mcp_decorators_use_default_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """无上下文参数的旧 SDK 装饰器仍复用默认安全会话及原 ID 配对执行路径。"""
    import mcp.server

    class LegacyServer:
        """仅模拟旧版 SDK 的注册 API，工具及文件读取使用真实生产执行器。"""

        def __init__(self, name: str) -> None:
            """保存装饰器注册的处理函数。"""
            self.handlers: dict[str, Any] = {}

        def _register(self, name: str) -> Callable[[Any], Any]:
            """将真实回调保存为可调用测试入口。"""
            def decorate(handler: Any) -> Any:
                """只记录回调，不改变其安全行为。"""
                self.handlers[name] = handler
                return handler
            return decorate

        def list_tools(self) -> Callable[[Any], Any]:
            """模拟旧版工具列表装饰器。"""
            return self._register("list")

        def call_tool(self) -> Callable[[Any], Any]:
            """模拟旧版工具调用装饰器。"""
            return self._register("call")

    monkeypatch.setattr(mcp.server, "Server", LegacyServer)
    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=tmp_path / "traces")
    server = registry.create_mcp_server()
    assert len(await server.handlers["list"]()) == 8
    codes = []
    for _ in range(3):
        result = await server.handlers["call"]("mcp__backend_diag__read_workspace_file", {"path": "missing.log"})
        codes.append(ToolEnvelope.from_json(result[0].text).code)
    assert codes == ["EXEC_ERROR", "EXEC_ERROR", "CIRCUIT_OPEN"]
    assert len(registry.recorder.spans) == 3 and len(registry._sessions) == 0


@pytest.mark.parametrize("low_confidence", [False, True])
async def test_graph_optional_crag_mcp_compactor_full_loop(tmp_path: Path, low_confidence: bool) -> None:
    """真实图先纠错再进入压缩/Worker，KB 工具产生可评分证据，L1 始终置顶。"""
    pipeline = await _pipeline(tmp_path, threshold=.9999 if low_confidence else .35)
    registry = build_backend_diag_registry(workspace_root=tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path / "traces")
    client = FakeClient([_reply(calls=[_call("mcp__backend_diag__search_knowledge_base", {"query": "QD-STREAM-4092"})]), _reply()])
    compactor = ContextCompactor(task_outputs_dir=tmp_path / "outputs", transcripts_dir=tmp_path / "traces")
    graph = MvpDiagnosticGraph(client, tmp_path, transcripts_dir=tmp_path / "traces", compactor=compactor,
                               rag_pipeline=pipeline, extra_tool_schemas=registry.get_openai_tool_schemas(), extra_tool_handlers=registry.get_handlers())
    result = await graph.arun("QD-STREAM-4092 历史根因", session_id="m4-graph")
    assert result.status == "COMPLETED" and result.state["rag_retries"] == int(low_confidence)
    assert client.requests[0][0]["content"].startswith(DEFAULT_L1_IMMUTABLE_BOUNDARY)
    initial = result.trace_spans[0].detail["messages"][0]["content"]
    assert client.requests[0][0]["content"].startswith(initial)
    assert "严禁凭记忆编造" in client.requests[0][0]["content"] if low_confidence else "[KB:target" in client.requests[0][0]["content"]
    assert sum(span.action_name == "hybrid_rag_node" for span in result.trace_spans) == 1 + int(low_confidence)
    routes = [span.detail["route"] for span in result.trace_spans if span.action_name == "corrective_rag_router"]
    assert routes == (["rag_rewrite_retry_node", "rag_finalize_node"] if low_confidence else ["rag_finalize_node"])
    records = [json.loads(line) for line in result.transcript_path.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["meta"]["version"] == "v0.5"
    validate_message_pairing(result.state["messages"])


async def test_graph_namespaced_security_failure_circuit_and_default_compatibility(tmp_path: Path) -> None:
    """MCP 命名空间也不能越界、写 SQL 或逃避熔断；裸图仍是 v0.1。"""
    registry = build_backend_diag_registry(workspace_root=tmp_path, transcripts_dir=tmp_path / "traces")
    calls = [_reply(calls=[_call("mcp__backend_diag__read_workspace_file", {"path": "missing.log"}, str(index))]) for index in range(3)]
    calls += [_reply(calls=[_call("mcp__backend_diag__explain_sql", {"sql": "DELETE FROM x"})]), _reply()]
    result = await MvpDiagnosticGraph(FakeClient(calls), tmp_path, transcripts_dir=tmp_path / "traces",
                                     extra_tool_schemas=registry.get_openai_tool_schemas(), extra_tool_handlers=registry.get_handlers()).arun("检查探针保护")
    codes = [ToolEnvelope.from_json(message["content"]).code for message in result.state["messages"] if message["role"] == "tool"]
    assert codes == ["EXEC_ERROR", "EXEC_ERROR", "CIRCUIT_OPEN", "SECURITY_BLOCKED"]
    default = await MvpDiagnosticGraph(FakeClient([_reply()]), tmp_path, transcripts_dir=tmp_path / "traces").arun("默认")
    assert not any(span.stage == "RAG" for span in default.trace_spans)
    assert "rag_query" not in default.state
    assert json.loads(default.transcript_path.read_text(encoding="utf-8").splitlines()[-1])["meta"]["version"] == "v0.1"


def test_graph_extra_tool_conflicts_rejected(tmp_path: Path) -> None:
    """额外 handler/schema 不得覆盖已验收工具。"""
    with pytest.raises(ValueError, match="重名"):
        MvpDiagnosticGraph(FakeClient([]), tmp_path, extra_tool_handlers={"read_workspace_file": lambda args: "unused"})
    with pytest.raises(ValueError, match="重名"):
        MvpDiagnosticGraph(FakeClient([]), tmp_path, extra_tool_schemas=[{"function": {"name": "grep_logs"}}])


@pytest.mark.parametrize("mode", ["rag-ablation", "baseline-offline"])
def test_m4_offline_cli_real_algorithms_and_unchanged_scorer(tmp_path: Path, mode: str) -> None:
    """真实子进程运行评测，不能靠修改 v0.1 评分器伪造第五题通过。"""
    output = tmp_path / "report.json"
    process = subprocess.run(
        [sys.executable, str(ROOT / "eval/run_m4_rag_mcp_eval.py"), "--mode", mode, "--output", str(output), "--runtime-dir", str(tmp_path / "runtime")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["pipeline_ok"]
    if mode == "rag-ablation":
        assert report["queries"] == 10
        for metric in ("recall_at_3", "mrr_at_3"):
            assert report["metrics"]["hybrid_rrf_rerank"][metric] >= max(report["metrics"][method][metric] for method in ("vector_only", "fts_only"))
    else:
        assert report["results"][4]["passed"] and report["metrics"]["protocol_compliance_rate"] == 1
        assert report["metrics"]["token_source"] == "offline_character_estimate"
        assert "历史根因证据" in report["results"][4]["final_answer"]


@pytest.mark.parametrize("prompt", ["读一下 config.py", "读取 ../.env", "看看 git diff", "搜索 UserService 的定义"])
async def test_gate_skips_pure_workspace_query(tmp_path: Path, prompt: str) -> None:
    """纯工作区任务不消耗前置检索，仍走压缩安全点，保留主动 KB 工具。"""
    pipeline = await _pipeline(tmp_path)
    registry = build_backend_diag_registry(workspace_root=tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path / "traces")
    worker = FakeClient([_reply()])
    graph = MvpDiagnosticGraph(worker, tmp_path, transcripts_dir=tmp_path / "traces", rag_pipeline=pipeline,
                               compactor=ContextCompactor(task_outputs_dir=tmp_path / "out", transcripts_dir=tmp_path / "traces"),
                               extra_tool_schemas=registry.get_openai_tool_schemas(), extra_tool_handlers=registry.get_handlers())
    result = await graph.arun(prompt)
    assert result.status == "COMPLETED" and not pipeline.recorder.spans and "rag_query" not in result.state
    assert any(span.action_name == "rag_gate" and span.detail["route"] == "inject_and_compact_node"
               for span in result.trace_spans)
    assert any(t["function"]["name"].endswith("search_knowledge_base") for t in worker.options[0]["tools"])


async def test_gate_keeps_fault_with_file_and_charges_rewrite(tmp_path: Path) -> None:
    """包含文件路径的故障仍召回，并把改写和 Worker 都计入会话。"""
    from codesentinel.runtime.workflow import TokenBudget

    pipeline = await _pipeline(tmp_path, threshold=.9999)
    pipeline.llm_client = FakeClient([_reply("历史")])
    worker = FakeClient([_reply()])
    budget = TokenBudget(50_000)
    graph = MvpDiagnosticGraph(worker, tmp_path, transcripts_dir=tmp_path / "traces", rag_pipeline=pipeline)
    result = await graph.arun("读 config.py，分析 QD-STREAM-4092", token_budget=budget)
    assert result.status == "COMPLETED" and result.state["rag_retries"] == 1
    assert budget.used == 10
