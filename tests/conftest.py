"""Shared pytest fixtures using isolated temp directories."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from investment_research.api.main import create_app
from investment_research.config.settings import Settings
from investment_research.services.research_service import ResearchService


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_chunks",
        graph_storage_path=str(tmp_path / "kg.json"),
        document_storage_dir=str(tmp_path / "uploads"),
        sample_data_dir=str(Path("data/sample")),
        obsidian_vault_path=str(tmp_path / "vault"),
        embedding_provider="hash",
        enable_llm_fallback=True,
        auth_enabled=False,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def service(temp_settings: Settings) -> ResearchService:
    return ResearchService(temp_settings)


@pytest.fixture()
def client(temp_settings: Settings) -> TestClient:
    app = create_app(temp_settings)
    return TestClient(app)
