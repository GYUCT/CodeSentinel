"""M4 双路消融、真实 PG/Redis MCP 探针与 v0.5 六题复测；保留所有失败现场。"""

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.completion_create_params import ResponseFormat
from redis.asyncio import Redis

from codesentinel.config import Settings, get_settings
from codesentinel.db.postgres import AsyncConnection
from codesentinel.graph.mvp_graph import MvpDiagnosticGraph
from codesentinel.harness.compactor import ContextCompactor, estimate_messages_chars
from codesentinel.harness.protocol import ToolEnvelope
from codesentinel.harness.trace import TraceRecorder
from codesentinel.llm.client import ChatResult, DeepSeekChatClient
from codesentinel.llm.embedding import DualModeEmbeddingClient
from codesentinel.mcp.registry import McpToolRegistry, build_backend_diag_registry
from codesentinel.rag.chunker import load_knowledge_directory
from codesentinel.rag.reranker import HybridReranker
from codesentinel.rag.retriever import CorrectiveRagPipeline, InMemoryHybridStore, KnowledgeStoreProtocol, PostgresHybridStore
from run_m3_compactor_eval import OfflineM3Client, _call, _reply
from run_v01_baseline import prepare_fixture, score_result

ABLATION_QUERIES = [
    ("QD-STREAM-4092", "qd_redis_stream_4092"),
    ("Redis Stream 消费者 pending 未 ACK 持续堆积", "qd_redis_stream_4092"),
    ("SLOW_SQL_HIDDEN", "mysql_slow_sql_index"),
    ("慢查询 Using filesort 联合索引 回表", "mysql_slow_sql_index"),
    ("TX_LOCK_ORDER_RACE", "spring_tx_lock_order"),
    ("领券接口并发超卖锁提前释放", "spring_tx_lock_order"),
    ("MQ_DLQ_DUP_CONSUME", "rocketmq_dlq_idempotency"),
    ("RocketMQ 死信重放重复消费与订单唯一约束", "rocketmq_dlq_idempotency"),
    ("PG_LOCK_TIMEOUT_55P03", "pg_mvcc_lock_wait"),
    ("PostgreSQL 长事务 MVCC VACUUM 连接池等待", "pg_mvcc_lock_wait"),
]


def _offline_settings(runtime_dir: Path) -> Settings:
    """强制零网络的 M0 本地向量与本地精排，不继承 .env 中的云端配置。"""
    return Settings(_env_file=None, embedding_provider="local_hash_or_fastembed", rerank_provider="lexical_fallback", runtime_dir=runtime_dir)


async def prepare_store(
    backend: str, settings: Settings, embedding: DualModeEmbeddingClient,
) -> tuple[KnowledgeStoreProtocol, int]:
    """真实读取五篇文档并按 doc_id 幂等入库，不清理其他知识文档。"""
    chunks = load_knowledge_directory(ROOT / "knowledge_base")
    vectors = await embedding.embed_texts([f"{chunk.error_signature}\n{chunk.title}\n{chunk.content}" for chunk in chunks])
    store = PostgresHybridStore(settings.pg_dsn.get_secret_value()) if backend == "pg" else InMemoryHybridStore()
    count = await store.upsert_chunks(chunks, vectors)
    return store, count


async def run_rag_ablation(backend: str, runtime_dir: Path) -> dict[str, Any]:
    """固定同一语料与十条相关文档标签，比较单路原始排序与双路 RRF+精排。"""
    settings = get_settings() if backend == "pg" else _offline_settings(runtime_dir)
    embedding = DualModeEmbeddingClient(settings)
    try:
        store, chunk_count = await prepare_store(backend, settings, embedding)
        reranker = HybridReranker(settings)
        rows: list[dict[str, Any]] = []
        for query, expected in ABLATION_QUERIES:
            vector = (await embedding.embed_texts([query]))[0]
            row: dict[str, Any] = {"query": query, "expected_doc_id": expected}
            for label, mode in (("vector_only", "vector"), ("fts_only", "fts"), ("hybrid_rrf_rerank", "hybrid")):
                candidates = await store.search(query, vector, mode=mode, candidate_k=15)
                ranked = await reranker.rerank(query, candidates, top_k=3) if mode == "hybrid" else candidates[:3]
                ids = [item.chunk.doc_id for item in ranked]
                rank = ids.index(expected) + 1 if expected in ids else None
                row[label] = {"doc_ids": ids, "recall_at_3": float(rank is not None), "mrr_at_3": 1 / rank if rank else 0.0,
                              "hits": [asdict(item) for item in ranked]}
            rows.append(row)
        metrics = {label: {metric: sum(row[label][metric] for row in rows) / len(rows) for metric in ("recall_at_3", "mrr_at_3")}
                   for label in ("vector_only", "fts_only", "hybrid_rrf_rerank")}
        return {"version": "v0.5", "mode": "rag-ablation", "backend": backend, "pipeline_ok": True,
                "chunk_count": chunk_count, "queries": len(rows), "metrics": metrics, "results": rows,
                "embedding_provider": settings.embedding_provider, "embedding_backend": "fastembed" if embedding._local_model else "feature_hash" if embedding._remote is None else "openai_compatible",
                "measurement_notice": "十条固定问题、每题一个相关文档的文档级 Recall@3/MRR@3；本地特征哈希不代表语义模型质量，不能外推生产检索效果。"}
    finally:
        await embedding.aclose()


async def run_mcp_probe(runtime_dir: Path) -> dict[str, Any]:
    """真实 PG 执行计划/索引、只读事务拒写及隔离 Redis PEL 诊断，不伪造探针结果。"""
    settings = get_settings()
    dsn, redis_url = settings.pg_dsn.get_secret_value(), settings.redis_url.get_secret_value()
    if not dsn or not redis_url:
        raise ValueError("mcp-probe 需要真实 PG_DSN 和 REDIS_URL")
    registry = build_backend_diag_registry(workspace_root=ROOT, pg_dsn=dsn, redis_url=redis_url,
                                           transcripts_dir=runtime_dir / ".transcripts")
    results: list[dict[str, Any]] = []

    async def probe(name: str, arguments: dict[str, Any], expected_code: str = "OK") -> ToolEnvelope:
        """每条探针实际执行并强断言信封状态，失败信封仍完整留存。"""
        envelope = await registry.execute("mcp__backend_diag__" + name, arguments)
        results.append({"tool": name, "arguments": arguments, "envelope": json.loads(envelope.to_json())})
        if envelope.code != expected_code:
            raise RuntimeError(f"探针 {name} 期望 {expected_code}，实际 {envelope.code}: {envelope.error}")
        return envelope

    plan = await probe("explain_sql", {"sql": "SELECT * FROM knowledge_chunks LIMIT 5"})
    assert json.loads(plan.data)["plan"]
    await probe("explain_sql", {"sql": "EXPLAIN ANALYZE DELETE FROM knowledge_chunks"}, "SECURITY_BLOCKED")
    indexes = await probe("inspect_pg_indexes", {"table_name": "knowledge_chunks"})
    definitions = " ".join(item["definition"] for item in json.loads(indexes.data)["indexes"])
    assert "hnsw" in definitions and "gin" in definitions
    read_only_rejected = False
    try:
        async with await AsyncConnection.connect(dsn, connect_timeout=5) as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                # WHERE FALSE 即使只读保护失效也不改变任何行；预期 PG 在执行前拒绝写命令。
                await conn.execute("DELETE FROM knowledge_chunks WHERE FALSE")
    except Exception as error:
        registry.recorder.record_span(0, "HOOK_TOOL", "read_only_transaction_guard", duration_ms=0, is_error=True,
                                      detail={"error_type": type(error).__name__, "sqlstate": getattr(error, "sqlstate", None), "error": str(error)})
        if getattr(error, "sqlstate", None) != "25006":
            raise
        read_only_rejected = True
    assert read_only_rejected
    key = "codesentinel:m4_probe:" + uuid4().hex
    client = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5)
    try:
        await client.xadd(key, {"fixture": "m4_isolated_unacked"})
        await client.xgroup_create(key, "m4_group", id="0")
        await client.xreadgroup("m4_group", "m4_consumer", {key: ">"}, count=1)
        observed = await probe("inspect_redis_stream", {"stream_key": key, "group": "m4_group"})
        pending = json.loads(observed.data)["pending"]["m4_group"]
        assert pending["summary"]["pending"] == 1 and pending["entries"]
    finally:
        try:
            await client.delete(key)
        finally:
            await client.aclose()
    for symbol in ("ContextCompactor", "ToolCircuitBreaker"):
        found = await probe("search_code_symbol", {"symbol": symbol, "path": "src"})
        assert ".py:" in found.data
    return {"version": "v0.5", "mode": "mcp-probe", "pipeline_ok": True, "read_only_transaction_rejected_write": read_only_rejected,
            "redis_fixture_key": key, "redis_fixture_cleaned": True, "results": results,
            "transcript_path": str(registry.recorder.transcript_path)}


class OfflineM4Client(OfflineM3Client):
    """只模拟模型选择知识检索，客观结果来自真实语料和实际 RAG，不伪造历史证据。"""

    async def chat_with_tools(
        self, messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam] | None = None,
        temperature: float = 0.0, max_tokens: int = 4096, response_format: ResponseFormat | None = None,
    ) -> ChatResult:
        """第五题执行具名知识工具，其他五题保持 M3 离线策略和早停 Bad Case。"""
        if self.case_id != "v01_05_unknown_error_code_no_rag":
            return await super().chat_with_tools(messages, tools, temperature, max_tokens, response_format)
        self.calls += 1
        if self.calls == 1:
            result = _reply(calls=[_call("m4_kb_evidence", "mcp__backend_diag__search_knowledge_base", query="QD-STREAM-4092 历史根因证据")])
        else:
            evidence = [ToolEnvelope.from_json(str(message["content"])) for message in messages if message["role"] == "tool"]
            result = _reply("历史案例证据（非实时诊断）：\n" + "\n".join(str(item.data) for item in evidence if item and item.ok))
        prompt = max(1, estimate_messages_chars(messages) // 4)
        completion = max(1, len(json.dumps(result["assistant"], ensure_ascii=False)) // 4)
        result["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
        return result


async def run_baseline(mode: str, backend: str, runtime_dir: Path) -> dict[str, Any]:
    """挂载全部 M4 能力跑原六题，复用未修改的 v0.1 工具证据评分器。"""
    live = mode == "baseline-live"
    settings = get_settings() if live or backend == "pg" else _offline_settings(runtime_dir)
    embedding = DualModeEmbeddingClient(settings)
    live_client = DeepSeekChatClient(settings) if live else None
    rows: list[dict[str, Any]] = []
    run_id = uuid4().hex
    try:
        store, _ = await prepare_store(backend, settings, embedding)
        cases = json.loads((ROOT / "eval/cases_v01.json").read_text(encoding="utf-8"))
        for case in cases:
            pipeline = CorrectiveRagPipeline(store, embedding, HybridReranker(settings), live_client,
                                             transcripts_dir=runtime_dir / ".transcripts")
            workspace = prepare_fixture(case, runtime_dir / "m4_baseline_fixtures" / run_id)
            registry = build_backend_diag_registry(
                workspace_root=workspace, pg_dsn=settings.pg_dsn.get_secret_value() if live else None,
                redis_url=settings.redis_url.get_secret_value() if live else None, rag_pipeline=pipeline,
                transcripts_dir=runtime_dir / ".transcripts",
            )
            compactor = ContextCompactor(task_outputs_dir=runtime_dir / ".task_outputs", transcripts_dir=runtime_dir / ".transcripts", llm_client=live_client)
            client = live_client if live_client is not None else OfflineM4Client(case["case_id"])
            result = await MvpDiagnosticGraph(
                client, workspace, skills_dir=ROOT / "skills", transcripts_dir=runtime_dir / ".transcripts", compactor=compactor,
                rag_pipeline=pipeline, extra_tool_schemas=registry.get_openai_tool_schemas(), extra_tool_handlers=registry.get_handlers(),
            ).arun(case["prompt"], session_id=f"m4_{run_id[:10]}_{case['case_id']}")
            row = score_result(case, result)
            if case["case_id"] == "v01_05_unknown_error_code_no_rag":
                # 追加 M4 严格核验：只接受知识工具返回且与实际语料块逐字相同的文档。
                # 原 v0.1 评分器不改动，也不能将 L2/用户回显当工具事实。
                actual_chunks = {chunk.content for chunk in load_knowledge_directory(ROOT / "knowledge_base")
                                 if chunk.error_signature == "QD-STREAM-4092"}
                kb_call_ids = {call["id"] for message in result.state["messages"] if message["role"] == "assistant"
                               for call in message.get("tool_calls", []) if call["function"]["name"] == "mcp__backend_diag__search_knowledge_base"}
                verified = False
                for message in result.state["messages"]:
                    if message["role"] != "tool" or message.get("tool_call_id") not in kb_call_ids:
                        continue
                    envelope = ToolEnvelope.from_json(message["content"])
                    if envelope is not None and envelope.ok:
                        evidence = json.loads(envelope.data)
                        verified = verified or any(doc.get("error_signature") == "QD-STREAM-4092"
                                                   and doc.get("content") in actual_chunks and "历史根因证据" in doc["content"]
                                                   for doc in evidence.get("documents", []))
                row["verified_kb_document_evidence"] = verified
                if not verified:
                    row["passed"] = False
                    row["bad_case_summary"] = (row["bad_case_summary"] + "; " if row["bad_case_summary"] else "") + "缺少与实际语料一致的知识工具文档原文"
            row.update(rag_retries=result.state.get("rag_retries", 0), rag_top_score=result.state.get("rag_top_score", 0),
                       rag_trace_path=str(pipeline.recorder.transcript_path), rerank_trace_path=str(pipeline.reranker.recorder.transcript_path))
            # 前置改写已由图计入 token；工具内的二次检索改写和 L4 摘要用量需额外计入。
            usages = [span.detail["response"]["usage"] for span in pipeline.recorder.spans if "response" in span.detail]
            all_prompt = sum(usage["prompt_tokens"] for usage in usages)
            all_completion = sum(usage["completion_tokens"] for usage in usages)
            graph_rewrites = [span for span in result.trace_spans if span.action_name in {"intake_rewrite_node", "rag_rewrite_retry_node"}]
            # 以图已计入的改写请求数扣除 pipeline 同序列记录，避免双计。
            accounted = usages[:sum(span.token_delta > 0 for span in graph_rewrites)]
            extra_prompt = all_prompt - sum(usage["prompt_tokens"] for usage in accounted)
            extra_completion = all_completion - sum(usage["completion_tokens"] for usage in accounted)
            archives = {span.detail["archive_path"] for span in result.trace_spans if span.stage == "COMPACT" and span.detail.get("archive_path")}
            for archive in archives:
                for line in Path(archive).read_text(encoding="utf-8").splitlines():
                    usage = json.loads(line).get("detail", {}).get("response", {}).get("usage", {})
                    extra_prompt += usage.get("prompt_tokens", 0)
                    extra_completion += usage.get("completion_tokens", 0)
            row["prompt_tokens"] += extra_prompt
            row["completion_tokens"] += extra_completion
            row["total_tokens"] += extra_prompt + extra_completion
            rows.append(row)
    finally:
        await embedding.aclose()
        if live_client is not None:
            await live_client.aclose()
    valid = sum(row["valid_protocol_messages"] for row in rows)
    count = sum(row["protocol_messages"] for row in rows)
    ok = len(rows) == 6 and count == valid and all(row["status"] == "COMPLETED" for row in rows) and rows[4]["passed"]
    if not live:
        ok = ok and all(row["passed"] for row in rows[:5]) and not rows[5]["passed"]
    return {"version": "v0.5", "mode": "live" if live else "offline", "backend": backend, "pipeline_ok": ok,
            "measurement_notice": "真实 API 对话/改写/摘要 Token；六题样本，仅历史知识证据不代表线上实时事实。" if live else
            "离线模型脚本选择工具，实际文件/语料/检索执行；Token 为字符估算，不是模型性能测量。",
            "metrics": {"cases": len(rows), "passed": sum(row["passed"] for row in rows),
                        "protocol_compliance_rate": valid / count if count else 1.0,
                        "total_tokens": sum(row["total_tokens"] for row in rows), "token_source": "api_usage" if live else "offline_character_estimate"},
            "results": rows}


def _save(report: dict[str, Any], output: Path) -> None:
    """报告落盘包括失败状态；不覆盖 v0.1/v0.3 报告。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), **report}, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _print_report(report: dict[str, Any]) -> None:
    """打印消融或三版本对比，保留每题 Bad Case，不以最终答案代替工具证据。"""
    if report["mode"] == "rag-ablation":
        print(report["measurement_notice"])
        print("\n| 方法 | Recall@3 | MRR@3 |\n|---|---:|---:|")
        for method, metrics in report["metrics"].items():
            print(f"| {method} | {metrics['recall_at_3']:.3f} | {metrics['mrr_at_3']:.3f} |")
    elif report["mode"] in {"live", "offline"}:
        print(report["measurement_notice"])
        previous = []
        for filename in ("v01_mvp_baseline.json", "v03_m3_compacted.json"):
            file = ROOT / "eval/reports" / filename
            data = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
            if data and data.get("mode") != report["mode"]:
                print(f"{filename} 与本次模式不同，Token 不作同条件性能对比。")
            previous.append({row["case_id"]: row for row in data.get("results", [])})
        print("\n| case_id | v0.1 → v0.3 → v0.5 客观证据验收 | v0.5 Tokens |\n|---|---|---:|")
        for row in report["results"]:
            states = ["PASS" if old.get(row["case_id"], {}).get("passed") else "BAD_CASE" for old in previous]
            states.append("PASS" if row["passed"] else "BAD_CASE")
            print(f"| {row['case_id']} | {' → '.join(states)} | {row['total_tokens']} |")
            if row["bad_case_summary"]:
                print("Bad Case: " + row["bad_case_summary"])
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> int:
    """按授权模式执行并落报告，任何异常都保存独立失败 Trace 与非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rag-ablation", "mcp-probe", "baseline-live", "baseline-offline"), default="rag-ablation")
    parser.add_argument("--backend", choices=("memory", "pg"), default="memory")
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / ".runtime_data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    name = "m4_rag_ablation.json" if args.mode == "rag-ablation" else "m4_mcp_probe.json" if args.mode == "mcp-probe" else "v05_m4_rag_mcp.json"
    output = args.output or ROOT / "eval/reports" / name
    recorder = TraceRecorder("m4_eval_" + uuid4().hex, args.runtime_dir / ".transcripts")
    try:
        if args.mode == "rag-ablation":
            report = asyncio.run(run_rag_ablation(args.backend, args.runtime_dir))
        elif args.mode == "mcp-probe":
            report = asyncio.run(run_mcp_probe(args.runtime_dir))
        else:
            report = asyncio.run(run_baseline(args.mode, args.backend, args.runtime_dir))
    except Exception as error:
        recorder.record_span(0, "EXIT", args.mode, duration_ms=0, is_error=True,
                              detail={"error_type": type(error).__name__, "error": str(error)})
        report = {"version": "v0.5", "mode": args.mode, "backend": args.backend, "pipeline_ok": False,
                  "error_type": type(error).__name__, "error": str(error), "transcript_path": str(recorder.transcript_path)}
        _save(report, output)
        print(f"FAIL: {type(error).__name__}; 完整现场: {recorder.transcript_path}")
        return 1
    _save(report, output)
    _print_report(report)
    print(f"报告: {output.resolve()}")
    return 0 if report["pipeline_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
