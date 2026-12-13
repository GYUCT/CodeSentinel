"""M7 固定题集消融。只用原问检索，复用两路候选，标签仅供校验和计分。"""

import argparse
import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
import json
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codesentinel.config import Settings
from codesentinel.db.postgres import AsyncConnection
from codesentinel.harness.trace import TraceRecorder
from codesentinel.llm.embedding import DualModeEmbeddingClient
from codesentinel.rag.chunker import KnowledgeChunk, build_searchable_lexemes, load_knowledge_directory
from codesentinel.rag.reranker import HybridReranker, RankedChunk
from codesentinel.rag.retriever import InMemoryHybridStore, reciprocal_rank_fusion

CATEGORIES = ("exact_and_near_code", "colloquial_semantic", "hybrid_symptom")
METHODS = ("vector_only", "fts_only", "hybrid_rrf", "hybrid_rrf_rerank")
METRICS = ("recall_at_1", "recall_at_3", "mrr_at_3", "precision_at_3")
CANDIDATE_K = 15
RRF_K = 60
REPORT_NAME = "m7_four_way_rag_ablation"
QUERY_FILE = ROOT / "eval/rag_ablation_queries_v2.json"


def load_queries(path: Path, doc_ids: set[str]) -> list[dict[str, str]]:
    """拒绝缺字段、空文本、重复问题、未知标签和不均衡分组，防止静默改变分母。"""
    rows = json.loads(path.read_text(encoding="utf-8"))
    fields = {"query_id", "category", "query", "expected_doc_id"}
    if not isinstance(rows, list) or len(rows) != 30:
        raise ValueError("M7 必须提供 30 题")
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields or any(
            not isinstance(v, str) or not v.strip() or v.strip() != v for v in row.values()
        ):
            raise ValueError("题目字段不合法")
        if row["expected_doc_id"] not in doc_ids:
            raise ValueError(f"找不到目标文档 {row['expected_doc_id']}")
    if Counter(r["category"] for r in rows) != {key: 10 for key in CATEGORIES}:
        raise ValueError("要求三类各 10 题")
    if any(len({r[field] for r in rows}) != len(rows) for field in ("query_id", "query")):
        raise ValueError("题号或问题重复")
    return rows


async def _embed(client: DualModeEmbeddingClient, texts: list[str]) -> list[list[float]]:
    """按输入顺序小批量调用 M0 客户端，避免将全部语料塞进一次云端请求。"""
    vectors = []
    for offset in range(0, len(texts), 8):
        vectors.extend(await client.embed_texts(texts[offset:offset + 8]))
    return vectors


@asynccontextmanager
async def _index(
    settings: Settings, backend: str, chunks: list[KnowledgeChunk], vectors: list[list[float]],
) -> AsyncIterator[InMemoryHybridStore | AsyncConnection]:
    """建立独立实验索引；PG 临时表随会话释放，已有知识表及向量空间不受影响。"""
    if backend == "memory":
        store = InMemoryHybridStore()
        await store.upsert_chunks(chunks, vectors)
        yield store
        return
    dsn = settings.pg_dsn.get_secret_value()
    if not dsn:
        raise ValueError("请配置 PG_DSN")
    async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
        async with conn.transaction():
            await conn.execute(
                "CREATE TEMP TABLE m7_chunks (id integer, embedding vector(1024), content_tsv tsvector)"
            )
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO pg_temp.m7_chunks VALUES (%s, %s::vector, to_tsvector('simple', %s))",
                    [(i, json.dumps(v, allow_nan=False), build_searchable_lexemes(
                        c.content, title=c.title, error_signature=c.error_signature,
                    )) for i, (c, v) in enumerate(zip(chunks, vectors, strict=True), 1)],
                )
            await conn.execute("CREATE INDEX m7_vec ON pg_temp.m7_chunks USING hnsw (embedding vector_cosine_ops)")
            await conn.execute("CREATE INDEX m7_fts ON pg_temp.m7_chunks USING gin (content_tsv)")
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL statement_timeout = '10s'")
            # 小表默认更倾向顺序扫描；本实验特意验证两种索引路径。
            await conn.execute("SET LOCAL enable_seqscan = off")
            yield conn


async def _recall(
    index: InMemoryHybridStore | AsyncConnection, query: str, vector: list[float],
) -> tuple[list[int], list[int]]:
    """两路各检索一次，全文路不使用向量、精排或目标文档信息。"""
    if isinstance(index, InMemoryHybridStore):
        vec = await index.search(query, vector, mode="vector", candidate_k=CANDIDATE_K)
        fts = await index.search(query, [], mode="fts", candidate_k=CANDIDATE_K)
        return [item.chunk_id for item in vec], [item.chunk_id for item in fts]
    terms = sorted(set(build_searchable_lexemes(query).casefold().split()))
    cursor = await index.execute(
        "SELECT id FROM pg_temp.m7_chunks ORDER BY embedding <=> %s::vector LIMIT %s",
        (json.dumps(vector, allow_nan=False), CANDIDATE_K),
    )
    vector_ids = [row[0] for row in await cursor.fetchall()]
    cursor = await index.execute(
        "WITH q AS (SELECT to_tsquery('simple', string_agg(NULLIF(plainto_tsquery('simple', term)::text, ''), ' | ')) AS query "
        "FROM unnest(%s::text[]) AS term) "
        "SELECT id FROM pg_temp.m7_chunks, q WHERE content_tsv @@ q.query "
        "ORDER BY ts_rank_cd(content_tsv, q.query) DESC, id LIMIT %s",
        (terms, CANDIDATE_K),
    )
    return vector_ids, [row[0] for row in await cursor.fetchall()]


def _score(ids: Sequence[int], chunks: list[KnowledgeChunk], expected: str) -> dict[str, Any]:
    """保留每篇文档首次出现的名次；一题一个相关文档，空缺位按未命中计。"""
    docs = list(dict.fromkeys(chunks[i - 1].doc_id for i in ids))[:3]
    rank = docs.index(expected) + 1 if expected in docs else None
    return {"chunk_ids": list(ids), "doc_ids": docs, "rank": rank, "recall_at_1": float(rank == 1),
            "recall_at_3": float(rank is not None), "mrr_at_3": 1 / rank if rank else 0.0,
            "precision_at_3": 1 / 3 if rank else 0.0}


async def _evaluate(
    index: InMemoryHybridStore | AsyncConnection, chunks: list[KnowledgeChunk],
    row: dict[str, str], vector: list[float], reranker: HybridReranker,
) -> dict[str, Any]:
    """只精排一次相同的 RRF 候选，从实际精排 Span 读取是否降级。"""
    vec, fts = await _recall(index, row["query"], vector)
    vr = {key: i for i, key in enumerate(vec, 1)}
    tr = {key: i for i, key in enumerate(fts, 1)}
    fused = reciprocal_rank_fusion(vr, tr, k=RRF_K)[:CANDIDATE_K]
    candidates = [RankedChunk(chunks[i - 1], i, vr.get(i), tr.get(i), score, 0.0) for i, score in fused]
    ranked = await reranker.rerank(row["query"], candidates, top_k=CANDIDATE_K)
    backend = reranker.recorder.spans[-1].detail["backend"] if candidates else "unused"
    groups = (vec, fts, [c.chunk_id for c in candidates], [c.chunk_id for c in ranked])
    return {**row, "rerank_backend": backend, **{
        name: _score(ids, chunks, row["expected_doc_id"]) for name, ids in zip(METHODS, groups, strict=True)
    }}


def _metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """逐题宏平均，保留未命中及不足三个文档的查询。"""
    return {method: {metric: fmean(row[method][metric] for row in rows) for metric in METRICS}
            for method in METHODS}


async def run_ablation(backend: str, settings: Settings, recorder: TraceRecorder) -> dict[str, Any]:
    """在固定语料上比较四组排名，保留逐题原始候选和实际后端信息。"""
    chunks = load_knowledge_directory(ROOT / "knowledge_base")
    docs = {c.doc_id for c in chunks}
    if len(docs) != 22 or len(chunks) < 60:
        raise ValueError("M7 评测需要 22 篇文档及至少 60 个分块")
    queries = load_queries(QUERY_FILE, docs)
    reranker = HybridReranker(settings)
    async with DualModeEmbeddingClient(settings) as client:
        vectors = await _embed(client, [f"{c.error_signature}\n{c.title}\n{c.content}" for c in chunks])
        query_vectors = await _embed(client, [row["query"] for row in queries])
        if client._remote is not None:
            embedding_backend, model = "openai_compatible", settings.embedding_model
        elif client._local_model is not None:
            embedding_backend, model = "fastembed", "BAAI/bge-small-en-v1.5"
        else:
            embedding_backend, model = "feature_hash", None
    rows = []
    async with _index(settings, backend, chunks, vectors) as index:
        for i, (query, vector) in enumerate(zip(queries, query_vectors, strict=True), 1):
            start = perf_counter()
            try:
                result = await _evaluate(index, chunks, query, vector, reranker)
            except Exception as exc:
                recorder.record_span(i, "RAG", "m7.query", duration_ms=int((perf_counter() - start) * 1000),
                                     is_error=True, detail={**query, "error": str(exc)})
                raise
            recorder.record_span(i, "RAG", "m7.query", duration_ms=int((perf_counter() - start) * 1000), detail=result)
            rows.append(result)
    counts = Counter(row["rerank_backend"] for row in rows)
    warning = ""
    if embedding_backend == "feature_hash":
        warning = ("警告：当前使用 feature_hash，仅供流程验证。请配置 EMBEDDING_PROVIDER=openai_compatible、"
                   "EMBEDDING_MODEL=BAAI/bge-m3 和有效的 EMBEDDING_API_KEY，使用 --backend pg 重跑。")
    return {
        "warning": warning, "backend": backend, "embedding_backend": embedding_backend,
        "embedding_model": model, "rerank_backend": next(iter(counts)) if len(counts) == 1 else "mixed",
        "rerank_backend_counts": dict(counts), "rerank_model": settings.rerank_model if "openai_compatible" in counts else None,
        "doc_count": len(docs), "chunk_count": len(chunks), "queries": len(rows),
        "candidate_k": CANDIDATE_K, "rrf_k": RRF_K, "metrics": _metrics(rows),
        "by_category": {cat: _metrics([r for r in rows if r["category"] == cat]) for cat in CATEGORIES},
        "chunks": {i: {"doc_id": c.doc_id, "source": c.metadata["source_path"], "line": c.metadata["start_line"]}
                   for i, c in enumerate(chunks, 1)},
        "results": rows, "session_id": recorder.session_id, "rerank_session_id": reranker.recorder.session_id,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """展示真实后端、四张指标表与逐题未命中编号，保留原始精度供 JSON 复算。"""
    lines = ["# M7 四组检索消融", ""]
    if report["warning"]:
        lines.extend([f"> **{report['warning']}**", ""])
    engine = "pgvector HNSW 余弦与 tsvector GIN" if report["backend"] == "pg" else "内存余弦与 BM25"
    model = f"（{report['embedding_model']}）" if report["embedding_model"] else ""
    rerank_model = f"（{report['rerank_model']}）" if report["rerank_model"] else ""
    counts = "、".join(f"{name} {count} 题" for name, count in report["rerank_backend_counts"].items())
    lines.extend([
        f"{report['doc_count']} 篇文档，{report['chunk_count']} 个分块，{report['queries']} 题。"
        f"使用 {report['backend']} 后端（{engine}）。",
        "", f"- embedding_backend 使用 `{report['embedding_backend']}`{model}。",
        f"- rerank_backend 使用 `{report['rerank_backend']}`{rerank_model}。各后端实际处理题数为 {counts}。",
        "", f"原问不改写。每路最多保留 {CANDIDATE_K} 块，RRF 取 k={RRF_K}，仅最后一组对融合候选精排。"
        "按排名首次出现的 doc_id 去重取前三篇，空位算未命中。每题只有一篇相关文档，Precision@3 等于 Recall@3 除以 3。",
    ])
    for group, table in {"总体（30 题）": report["metrics"], **report["by_category"]}.items():
        label = f"{group}（10 题）" if group in CATEGORIES else group
        lines.extend(["", f"## {label}", "", "| 检索方式 | Recall@1 | Recall@3 | MRR@3 | Precision@3 |",
                      "|:---|---:|---:|---:|---:|"])
        for name, values in table.items():
            lines.append(f"| {name} | " + " | ".join(f"{values[key]:.4f}" for key in METRICS) + " |")
    lines.extend(["", "## 前三篇未命中的题号", ""])
    for method in METHODS:
        missed = [r["query_id"] for r in report["results"] if r[method]["rank"] is None]
        lines.append(f"- {method}　{'、'.join(missed) or '无'}")
    lines.extend(["", "参见[完整题集](../rag_ablation_queries_v2.json)与[逐题排名](m7_four_way_rag_ablation.json)。", ""])
    return "\n".join(lines)


def main() -> None:
    """内存模式强制离线，PG 使用项目配置，评测失败时留痕并返回非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("memory", "pg"), default="memory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval/reports")
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / ".runtime_data")
    args = parser.parse_args()
    recorder = TraceRecorder("m7_" + uuid4().hex, args.runtime_dir / ".transcripts")
    start = perf_counter()
    try:
        settings = (Settings(_env_file=ROOT / ".env", runtime_dir=args.runtime_dir) if args.backend == "pg"
                    else Settings(_env_file=None, embedding_provider="local_hash_or_fastembed",
                                  rerank_provider="lexical_fallback", runtime_dir=args.runtime_dir))
        report = asyncio.run(run_ablation(args.backend, settings, recorder))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / REPORT_NAME
        output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    except Exception as exc:
        recorder.record_span(0, "RAG", "m7.ablation", duration_ms=int((perf_counter() - start) * 1000), is_error=True,
                             detail={"backend": args.backend, "error_type": type(exc).__name__, "error": str(exc)})
        raise
    summary = {key: report[key] for key in ("backend", "embedding_backend", "rerank_backend", "warning", "metrics")}
    recorder.record_span(0, "RAG", "m7.ablation", duration_ms=int((perf_counter() - start) * 1000), detail=summary)
    print(json.dumps({"event": "m7.completed", "output": str(output), **summary}, ensure_ascii=True))


if __name__ == "__main__":
    main()
