"""Runtime configuration, read from environment variables prefixed ``RAG_``."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("var")

    # Chunking (sizes are in approximate tokens)
    chunk_tokens: int = Field(220, ge=32)
    chunk_overlap: int = Field(40, ge=0)

    # Embeddings
    embedder: Literal["hashing", "fastembed"] = "fastembed"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    model_cache_dir: Path = Path(".models")

    # Retrieval
    candidate_k: int = Field(30, ge=1)
    top_k: int = Field(5, ge=1)
    rrf_k: int = Field(60, ge=1)
    reranker: Literal["none", "lexical", "cross-encoder"] = "cross-encoder"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    mmr_lambda: float = Field(0.75, ge=0.0, le=1.0)
    neighbor_window: int = Field(1, ge=0)
    context_tokens: int = Field(1800, ge=100)
    multi_query: bool = False
    # The system abstains, without calling the model, only when both the reranker
    # relevance and the embedding similarity of the best hits fall below these.
    min_relevance: float = Field(0.02, ge=0.0, le=1.0)
    min_similarity: float = Field(0.62, ge=-1.0, le=1.0)

    # Generation
    llm: Literal["extractive", "ollama", "openai"] = "ollama"
    llm_model: str = "qwen2.5:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    llm_timeout_s: float = 120.0

    # Semantic cache
    cache_enabled: bool = True
    cache_threshold: float = Field(0.97, ge=0.0, le=1.0)

    # API
    api_key: str = ""
    rate_limit_per_minute: int = Field(60, ge=1)
    max_upload_bytes: int = 10 * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.data_dir / "recall.db"
