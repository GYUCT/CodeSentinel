"""云端兼容 rerank 与确定性本地精排；失败保留 Trace 并降级。"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
import logging
import math
import re
from time import perf_counter
from uuid import uuid4

import httpx

from codesentinel.config import Settings, get_settings
from codesentinel.harness.trace import TraceRecorder
from codesentinel.rag.chunker import KnowledgeChunk, build_searchable_lexemes

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankedChunk:
    """记录两路名次、RRF 和精排分数，避免将融合分数误当概率。"""

    chunk: KnowledgeChunk
    chunk_id: int
    vec_rank: int | None
    fts_rank: int | None
    rrf_score: float
    rerank_score: float


class HybridReranker:
    """可审计的双模精排器，分数稳定限制在 [0,1]。"""

    def __init__(self, settings: Settings | None = None) -> None:
        """默认使用项目配置；构造时不联网，独立 Trace 记录云端失败现场。"""
        self._settings = settings if settings is not None else get_settings()
        self.recorder = TraceRecorder("rerank_" + uuid4().hex, self._settings.runtime_dir / ".transcripts")

    def _local(self, query: str, candidates: Sequence[RankedChunk]) -> list[RankedChunk]:
        """按精确错误码、词素覆盖/Jaccard 与归一化 RRF 排名计算可解释分数。"""
        terms = set(build_searchable_lexemes(query).casefold().split())
        largest = max((item.rrf_score for item in candidates), default=1.0) or 1.0
        result: list[RankedChunk] = []
        for item in candidates:
            chunk = item.chunk
            document = set(build_searchable_lexemes(chunk.content, title=chunk.title, error_signature=chunk.error_signature).casefold().split())
            shared = len(terms & document)
            coverage = shared / len(terms) if terms else 0.0
            jaccard = shared / len(terms | document) if terms | document else 0.0
            sig = chunk.error_signature
            exact = bool(sig) and re.search(r"(?<![A-Za-z0-9_-])" + re.escape(sig) + r"(?![A-Za-z0-9_-])", query, re.IGNORECASE) is not None
            score = (.55 + .32 * coverage + .08 * jaccard if exact else .72 * coverage + .23 * jaccard)
            score += .05 * item.rrf_score / largest
            result.append(replace(item, rerank_score=min(1.0, max(0.0, score))))
        return result

    async def rerank(self, query: str, candidates: Sequence[RankedChunk], *, top_k: int = 4) -> list[RankedChunk]:
        """云端异常或非法响应时留痕并使用本地精排，稳定排序后返回 Top-k。"""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k 必须为正整数")
        if not candidates:
            return []
        started = perf_counter()
        detail: dict[str, object] = {"query": query, "candidate_ids": [item.chunk_id for item in candidates], "backend": "lexical_fallback"}
        ranked = self._local(query, candidates)
        is_error = False
        key = self._settings.rerank_api_key.get_secret_value()
        if self._settings.rerank_provider == "openai_compatible" and key and not key.startswith("sk-optional-"):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.post(
                        self._settings.rerank_base_url.rstrip("/") + "/rerank",
                        headers={"Authorization": f"Bearer {key}"},
                        json={"model": self._settings.rerank_model, "query": query,
                              "documents": [f"{item.chunk.error_signature}\n{item.chunk.title}\n{item.chunk.content}" for item in candidates],
                              "top_n": len(candidates), "return_documents": False},
                    )
                    # 先保存响应现场；不序列化 request/headers，避免认证头进入轨迹。
                    detail.update(status_code=response.status_code, response=response.text)
                    try:
                        data = response.json()
                        # Python 解码器接受 NaN/Infinity，但它们不是合法 JSON；保留原文供失败复盘。
                        json.dumps(data, allow_nan=False)
                    except ValueError:
                        response.raise_for_status()
                        raise
                    detail["response"] = data
                    response.raise_for_status()
                values = data["results"]
                if len(values) != len(candidates) or {item["index"] for item in values} != set(range(len(candidates))):
                    raise ValueError("精排响应索引不完整或重复")
                ranked = []
                for value in values:
                    index, score = value["index"], value["relevance_score"]
                    if type(index) is not int or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError("精排返回非法分数或索引")
                    ranked.append(replace(candidates[index], rerank_score=float(score)))
                detail.update(backend="openai_compatible", response=data)
            except Exception as error:
                is_error = True
                ranked = self._local(query, candidates)
                detail.update(error_type=type(error).__name__, error=str(error), fallback="lexical_fallback")
                _logger.warning(json.dumps({"event": "rag.rerank_fallback", "error_type": type(error).__name__,
                                            "fallback": "lexical_fallback", "trace_path": str(self.recorder.transcript_path)}))
        ordered = sorted(ranked, key=lambda item: (-item.rerank_score, -item.rrf_score, item.chunk_id))[:top_k]
        detail["scores"] = [{"chunk_id": item.chunk_id, "score": item.rerank_score} for item in ordered]
        self.recorder.record_span(0, "RAG", "rerank", duration_ms=int((perf_counter() - started) * 1000), is_error=is_error, detail=detail)
        return ordered
