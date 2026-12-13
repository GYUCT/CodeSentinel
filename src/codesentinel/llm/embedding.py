"""双模向量底座；本地哈希仅保证可重复的结构测试，不宣称具备语义模型效果。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Sequence
from threading import Lock
from types import TracebackType
from typing import TYPE_CHECKING

from openai import AsyncOpenAI

from codesentinel.config import Settings, get_settings

if TYPE_CHECKING:
    from fastembed import TextEmbedding


_logger = logging.getLogger(__name__)


class DualModeEmbeddingClient:
    """两种本地枚举等价；所有返回向量均为有限浮点数、1024 维且 L2 范数为 1。"""

    def __init__(self, settings: Settings | None = None) -> None:
        """本地模式无需 API Key；云端模式与 DeepSeek 的对话端点完全解耦。"""
        self._settings = settings if settings is not None else get_settings()
        self._remote: AsyncOpenAI | None = None
        self._local_model: TextEmbedding | None = None
        self._local_attempted = False
        self._local_lock = Lock()
        if self._settings.embedding_provider == "openai_compatible":
            key = self._settings.embedding_api_key.get_secret_value()
            if not key or key == "sk-optional-siliconflow-key":
                raise ValueError("云端向量模式需要真实 EMBEDDING_API_KEY")
            self._remote = AsyncOpenAI(
                api_key=key,
                base_url=self._settings.embedding_base_url,
                timeout=60.0,
                max_retries=2,
            )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """每条输入对应一条单位向量；空批次直接返回，不触发网络或模型加载。"""
        if not texts:
            return []
        if self._remote is None:
            vectors = await asyncio.to_thread(self._embed_local, texts)
        else:
            response = await self._remote.embeddings.create(
                input=texts, model=self._settings.embedding_model, encoding_format="float"
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in ordered] != list(range(len(texts))):
                raise ValueError("Embedding 服务返回的数量或索引与输入不一致")
            # 云端错误维度不得悄悄补零，以免掩盖模型/DDL 配置错误。
            vectors = [self._normalise_vector(item.embedding) for item in ordered]
        if len(vectors) != len(texts):
            raise ValueError("Embedding 向量数量与输入不一致")
        _logger.info(json.dumps({
            "event": "embedding.completed",
            "provider": self._settings.embedding_provider,
            "backend": (
                "openai_compatible" if self._remote is not None
                else "fastembed" if self._local_model is not None else "feature_hash"
            ),
            "count": len(vectors),
            "dimensions": self._settings.embedding_dim,
        }))
        return vectors

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """在线程中串行加载/运行可选 CPU 模型；没有缓存时绝不下载模型。"""
        with self._local_lock:
            if not self._local_attempted:
                self._local_attempted = True
                try:
                    from fastembed import TextEmbedding

                    self._local_model = TextEmbedding(
                        model_name="BAAI/bge-small-en-v1.5",
                        cache_dir=str(self._settings.runtime_dir / "fastembed"),
                        local_files_only=True,
                    )
                except (ImportError, OSError, ValueError, RuntimeError) as error:
                    _logger.info(json.dumps({
                        "event": "embedding.local_hash_fallback",
                        "reason": type(error).__name__,
                        "downloads_allowed": False,
                    }))
            if self._local_model is not None:
                return [
                    self._normalise_vector(vector.tolist(), align_local=True)
                    for vector in self._local_model.embed(texts)
                ]
            return [self._hash_text(text) for text in texts]

    def _hash_text(self, text: str) -> list[float]:
        """字符 1~3 gram 与词特征经 SHA-256 稳定投影；不使用有进程盐的 hash()。"""
        normalised = " ".join(text.casefold().split())
        features = [
            f"word:{word}" for word in re.findall(r"\w+", normalised, flags=re.UNICODE)
        ]
        features.extend(
            f"char{size}:{normalised[index:index + size]}"
            for size in (1, 2, 3)
            for index in range(max(0, len(normalised) - size + 1))
        )
        if not features:
            features = ["empty_text"]
        vector = [0.0] * self._settings.embedding_dim
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self._settings.embedding_dim
            vector[index] += 1.0 if digest[8] & 1 else -1.0
        # 极端哈希抵消也不能返回余弦距离无法索引的零向量。
        if not any(vector):
            vector[0] = 1.0
        return self._normalise_vector(vector)

    def _normalise_vector(
        self, values: Sequence[float], *, align_local: bool = False
    ) -> list[float]:
        """本地模型可截断/补零，随后重新归一化；拒绝云端错维、NaN 与零范数。"""
        vector = [float(value) for value in values]
        dimension = self._settings.embedding_dim
        if align_local:
            vector = vector[:dimension]
            vector.extend([0.0] * (dimension - len(vector)))
        if len(vector) != dimension:
            raise ValueError(f"向量维度应为 {dimension}，实际为 {len(vector)}")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("向量不得含 NaN 或无穷值")
        norm = math.hypot(*vector)
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError("向量 L2 范数必须为有限正数")
        return [value / norm for value in vector]

    async def aclose(self) -> None:
        """释放可选云端连接；本地模式无 HTTP 资源。"""
        if self._remote is not None:
            await self._remote.close()

    async def __aenter__(self) -> DualModeEmbeddingClient:
        """允许以 async with 管理云端连接生命周期。"""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """退出时关闭 HTTP 连接，保留原始异常。"""
        await self.aclose()
