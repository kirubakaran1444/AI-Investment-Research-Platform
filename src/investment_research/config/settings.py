"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the local-first research platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "AI Investment Research Synthesis"
    app_env: str = "development"
    log_level: str = "INFO"

    # API & Frontend
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    frontend_port: int = 8501
    api_base_url: str = "http://127.0.0.1:8000"
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # Storage paths
    database_url: str = "sqlite:///./data/investment_research.db"
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection_name: str = "financial_research_chunks"
    graph_storage_path: str = "./data/knowledge_graph.json"
    document_storage_dir: str = "./data/uploads"
    sample_data_dir: str = "./data/sample"
    obsidian_vault_path: str = "./Investment-Research-Vault"

    # Chunking & retrieval
    chunk_size: int = 700
    chunk_overlap: int = 120
    default_top_k: int = 5
    min_similarity_score: float = 0.12

    # Embeddings: "hash" (offline zero-download default) | "chroma_default" | "ollama"
    embedding_provider: str = "hash"
    ollama_embedding_model: str = "nomic-embed-text"

    # Local SLM via Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:0.6b"
    ollama_timeout_seconds: int = 45
    enable_llm_fallback: bool = True

    # Security
    auth_enabled: bool = False
    secret_key: str = "dev-only-change-me-in-production-32bytes-min"
    access_token_expire_minutes: int = 120
    max_upload_size_mb: int = 25

    # Optional LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "ai-investment-research-synthesis"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        """Create required runtime directories safely."""
        for raw_path in (
            self.chroma_persist_dir,
            self.document_storage_dir,
            self.sample_data_dir,
            self.obsidian_vault_path,
        ):
            Path(raw_path).mkdir(parents=True, exist_ok=True)
        Path(self.graph_storage_path).parent.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_file = self.database_url.removeprefix("sqlite:///")
            if db_file and db_file != ":memory:":
                Path(db_file).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
