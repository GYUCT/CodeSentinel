"""M0 环境配置；导入模块不会联网或创建目录。"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """加载 UTF-8 .env；密钥默认脱敏，维度固定匹配 M0 的 vector(1024)。"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_judge_model: str = "deepseek-chat"
    session_token_budget: int = Field(default=100_000, gt=0)

    embedding_provider: Literal[
        "openai_compatible", "local_hash_or_fastembed", "local_fastembed"
    ] = "local_hash_or_fastembed"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, ge=1024, le=1024)

    rerank_provider: str = "lexical_fallback"
    rerank_api_key: SecretStr = SecretStr("")
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    pg_dsn: SecretStr = SecretStr("")
    redis_url: SecretStr = SecretStr("")
    runtime_dir: Path = Path(".runtime_data")
    target_repo_root: Path = Path(".")

    def ensure_runtime_dirs(self) -> None:
        """幂等创建三种归档目录；权限错误直接上抛，避免假装归档已就绪。"""
        for name in (".task_outputs", ".transcripts", ".journals"):
            (self.runtime_dir / name).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程内配置单例，并确保运行目录可创建；修改环境后需清空缓存。"""
    settings = Settings()
    settings.ensure_runtime_dirs()
    return settings

