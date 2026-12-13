"""M7 白盒验收：固定语料、门禁、主动 MCP 检索和四组真实离线排名。"""

from collections import Counter
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from typing import Any

import pytest

from codesentinel.config import Settings
from codesentinel.graph.mvp_graph import MvpDiagnosticGraph
from codesentinel.harness.protocol import ToolEnvelope
from codesentinel.llm.client import ChatResult
from codesentinel.llm.embedding import DualModeEmbeddingClient
from codesentinel.mcp.registry import build_backend_diag_registry
from codesentinel.rag.chunker import load_knowledge_directory
from codesentinel.rag.reranker import HybridReranker
from codesentinel.rag.retriever import CorrectiveRagPipeline, InMemoryHybridStore, should_trigger_rag

pytestmark = pytest.mark.offline
ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "knowledge_base"
QUERIES = ROOT / "eval/rag_ablation_queries_v2.json"
TOOL = "mcp__backend_diag__search_knowledge_base"
CATEGORIES = ("exact_and_near_code", "colloquial_semantic", "hybrid_symptom")
METHODS = ("vector_only", "fts_only", "hybrid_rrf", "hybrid_rrf_rerank")


def test_m7_corpus() -> None:
    """以生产加载器解析每份 Frontmatter，核对原主键、组件分布和全部新增签名。"""
    chunks = load_knowledge_directory(KB)
    docs = {c.doc_id: c for c in chunks}
    assert len(list(KB.rglob("*.md"))) == len(docs) == 22
    assert 60 <= len(chunks) <= 80
    assert {"qd_redis_stream_4092", "mysql_slow_sql_index", "spring_tx_lock_order",
            "rocketmq_dlq_idempotency", "pg_mvcc_lock_wait"} <= docs.keys()
    assert Counter(c.component_tag for c in docs.values()) == {
        "redis": 5, "mysql": 5, "spring_tx": 4, "rocketmq": 4, "concurrency": 4,
    }
    assert all(c.metadata["heading"] and c.title and c.error_signature for c in chunks)
    assert {c.error_signature for c in docs.values()} == {
        "QD-STREAM-4092", "SLOW_SQL_HIDDEN", "TX_LOCK_ORDER_RACE", "MQ_DLQ_DUP_CONSUME", "PG_LOCK_TIMEOUT_55P03",
        "QD-STREAM-4093", "REDIS_BIGKEY_TIMEOUT", "REDIS_CACHE_BREAKDOWN", "LUA_SCRIPT_BUSY_5001",
        "MYSQL_DEADLOCK_1213", "MYSQL_IMPLICIT_CAST", "MYSQL_DEEP_PAGINATION", "HIKARI_POOL_EXHAUSTED",
        "SPRING_SELF_INVOCATION", "SPRING_CHECKED_EX_NO_ROLLBACK", "SPRING_ASYNC_TX_LOST",
        "MQ_REBALANCE_STORM", "MQ_ORDER_MSG_BROKEN", "MQ_SEND_TIMEOUT_3002", "PG_BLOAT_AUTOVACUUM",
        "REDISSON_WATCHDOG_EXPIRE", "JVM_THREAD_POOL_OOM",
    }
    for doc in docs.values():
        assert should_trigger_rag(doc.error_signature, "FAULT_DIAGNOSIS")[0]


def test_m7_labels() -> None:
    """题号、问题和标签可审计，三组各十题并覆盖所有文档。"""
    rows = json.loads(QUERIES.read_text(encoding="utf-8"))
    assert len(rows) == len({r["query_id"] for r in rows}) == len({r["query"] for r in rows}) == 30
    assert Counter(r["category"] for r in rows) == {name: 10 for name in CATEGORIES}
    assert {r["expected_doc_id"] for r in rows} == {c.doc_id for c in load_knowledge_directory(KB)}
    for row in rows:
        assert set(row) == {"query_id", "category", "query", "expected_doc_id"}
        assert all(isinstance(value, str) and value.strip() for value in row.values())


@pytest.mark.parametrize("mode", ["FAULT_DIAGNOSIS", "PR_SECURITY_AUDIT"])
@pytest.mark.parametrize("prompt,expected", [
    ("读 config.py", False), ("尝试读取 ../../.env", False), (r"查看 C:\Windows\System32\config", False),
    ("对比 logs/timeout.log 和 src/RedisError.java", False), ("检查 git diff", False),
    ("对比 a.py 与 b.py，结合历史案例给出排查方案", True), ("查看日志后解释55P03", True),
    ("分析 org.apache.rocketmq.remoting.exception.RemotingTooMuchRequestException", True),
    ("看一下 src/a.py，为什么 Redis Stream 的 lag 在涨？", True), ("查询知识库中的券达架构", True),
    ("同类调用事务没回滚", True), ("消费者宕机，消息堆积", True), ("对比 a.py 和 b.py，排查QD-STREAM-4093", True),
    ("logs/timeout.log", False), ("Redis Stream lag/pending 的区别是什么？", True),
])
def test_intent_gate(prompt: str, expected: bool, mode: str) -> None:
    """纯本地请求跳过前置检索，路径不能覆盖独立的知识和故障信号。"""
    trigger, reason = should_trigger_rag(prompt, mode)
    assert trigger is expected and reason


class _Worker:
    """仅替换模型边界，在首次请求时观察前置调用，可主动查询一次真实知识工具。"""

    def __init__(self, pipeline: CorrectiveRagPipeline, proactive: bool) -> None:
        self.pipeline = pipeline
        self.proactive = proactive
        self.before_worker: int | None = None

    async def chat_with_tools(self, messages: list[Any], tools: list[Any] | None = None, **kwargs: Any) -> ChatResult:
        """记录 Worker 之前的轨迹数量，保证跳过门禁后工具仍能执行。"""
        calls = []
        if self.before_worker is None:
            self.before_worker = len(self.pipeline.recorder.spans)
            assert any(t["function"]["name"] == TOOL for t in tools or [])
            if self.proactive:
                calls.append({"id": "m7-kb", "type": "function", "function": {
                    "name": TOOL, "arguments": json.dumps({"query": "QD-STREAM-4093"}),
                }})
        return {"assistant": {"role": "assistant", "content": "" if calls else "完成", "tool_calls": calls},
                "finish_reason": "tool_calls" if calls else "stop",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


@pytest.mark.parametrize("enabled,prompt,trigger", [
    (True, "读取 ../.env", False), (False, "读取 config.py", True), (True, "读 config.py，解释 QD-STREAM-4093", True),
])
async def test_graph_intent_and_active_tool(tmp_path: Path, enabled: bool, prompt: str, trigger: bool) -> None:
    """触发和跳过均落盘，主动调用通过 HookBus 取回真实文档并配对原调用 ID。"""
    settings = Settings(_env_file=None, runtime_dir=tmp_path, embedding_provider="local_hash_or_fastembed",
                        rerank_provider="lexical_fallback")
    chunks = [c for c in load_knowledge_directory(KB) if c.component_tag == "redis"]
    store = InMemoryHybridStore()
    async with DualModeEmbeddingClient(settings) as client:
        await store.upsert_chunks(chunks, await client.embed_texts([c.content for c in chunks]))
        pipeline = CorrectiveRagPipeline(store, client, HybridReranker(settings), transcripts_dir=tmp_path)
        registry = build_backend_diag_registry(workspace_root=tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path)
        worker = _Worker(pipeline, proactive=not trigger)
        result = await MvpDiagnosticGraph(
            worker, tmp_path, rag_pipeline=pipeline, transcripts_dir=tmp_path, enable_rag_intent_gate=enabled,
            extra_tool_handlers=registry.get_handlers(), extra_tool_schemas=registry.get_openai_tool_schemas(),
        ).arun(prompt)
    assert result.status == "COMPLETED" and bool(worker.before_worker) is trigger
    records = [json.loads(line) for line in result.transcript_path.read_text(encoding="utf-8").splitlines()]
    gate, = [r for r in records if r.get("action_name") == "rag_intent_gate"]
    assert gate["stage"] == "RAG" and gate["detail"]["triggered"] is trigger
    assert gate["detail"]["enabled"] is enabled and gate["detail"]["reason"]
    assert ("rag_query" in result.state) is trigger
    if not trigger:
        assert not any(s.action_name in {"intake_rewrite_node", "hybrid_rag_node", "rag_rewrite_retry_node"}
                       for s in result.trace_spans)
        tool, = [m for m in result.state["messages"] if m["role"] == "tool"]
        envelope = ToolEnvelope.from_json(tool["content"])
        assert tool["tool_call_id"] == "m7-kb" and envelope and envelope.ok
        assert json.loads(envelope.data)["documents"][0]["doc_id"] == "qd_redis_stream_4093"


def test_memory_cli_and_metrics(tmp_path: Path) -> None:
    """子进程强制离线，独立复算融合次序、文档去重与各组宏平均，不约束哪组获胜。"""
    run = subprocess.run(
        [sys.executable, str(ROOT / "eval/run_m7_rag_ablation.py"), "--backend", "memory",
         "--output-dir", str(tmp_path), "--runtime-dir", str(tmp_path / "runtime")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=90,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "EMBEDDING_PROVIDER": "openai_compatible",
             "RERANK_PROVIDER": "openai_compatible", "EMBEDDING_API_KEY": "", "RERANK_API_KEY": ""},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads((tmp_path / "m7_four_way_rag_ablation.json").read_text(encoding="utf-8"))
    md = (tmp_path / "m7_four_way_rag_ablation.md").read_text(encoding="utf-8")
    assert report["doc_count"] == 22 and report["chunk_count"] >= 60
    assert report["backend"] == "memory" and report["rerank_backend"] == "lexical_fallback"
    assert report["embedding_backend"] in {"feature_hash", "fastembed"}
    if report["embedding_backend"] == "feature_hash":
        assert "EMBEDDING_PROVIDER=openai_compatible" in md[:250] and report["warning"]
    assert len(report["results"]) == 30 and set(report["by_category"]) == set(CATEGORIES)
    assert all(md.count(f"| {name} |") == 4 for name in METHODS)
    for row in report["results"]:
        scores: Counter[int] = Counter()
        for method in METHODS[:2]:
            for rank, key in enumerate(row[method]["chunk_ids"], 1):
                scores[key] += 1 / (60 + rank)
        fused = sorted(scores, key=lambda key: (-scores[key], key))[:15]
        assert row["hybrid_rrf"]["chunk_ids"] == fused
        assert sorted(row["hybrid_rrf_rerank"]["chunk_ids"]) == sorted(fused)
        for name in METHODS:
            hit = row[name]
            ids = list(dict.fromkeys(report["chunks"][str(i)]["doc_id"] for i in hit["chunk_ids"]))[:3]
            assert hit["doc_ids"] == ids
            target = row["expected_doc_id"]
            rank = ids.index(target) + 1 if target in ids else None
            assert hit["rank"] == rank and hit["recall_at_1"] == (rank == 1)
            assert hit["recall_at_3"] == (rank is not None)
            assert hit["mrr_at_3"] == (1 / rank if rank else 0)
            assert hit["precision_at_3"] == (1 / 3 if rank else 0)
    for cat, table in {"all": report["metrics"], **report["by_category"]}.items():
        rows = [row for row in report["results"] if cat == "all" or row["category"] == cat]
        assert set(table) == set(METHODS)
        for name in METHODS:
            for metric in ("recall_at_1", "recall_at_3", "mrr_at_3", "precision_at_3"):
                assert table[name][metric] == pytest.approx(fmean(row[name][metric] for row in rows))
