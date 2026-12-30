# 23 — Skills Traceability Matrix

| Skill | Status in M1 | Where Implemented |
|---|---|---|
| Python | Implemented | `src/investment_research/`, `frontend/`, `tests/` |
| REST APIs & FastAPI | Implemented | `src/investment_research/api/` |
| Streamlit | Implemented | `frontend/app.py` |
| LangChain | Implemented | `src/investment_research/rag/pipeline.py` (`Runnable` orchestration) |
| RAG & Hybrid Retrieval | Implemented | `src/investment_research/retrieval/` (ChromaDB + BM25 + RRF) |
| Embeddings & Vector DB | Implemented | `src/investment_research/embeddings/`, `retrieval/vector_store.py` |
| Citation Verification & Abstention | Implemented | `src/investment_research/citations/verifier.py` |
| SLM & Ollama | Implemented | `src/investment_research/slm/client.py` (`qwen3:0.6b` + fallback) |
| Prompt Engineering & Guardrails | Implemented | `src/investment_research/slm/prompts.py`, `security/prompt_guard.py` |
| Knowledge Graph | Implemented | `src/investment_research/knowledge_graph/` (NetworkX) |
| Contradiction Detection | Implemented | `src/investment_research/knowledge_graph/extractor.py` |
| Obsidian Second Brain / PKM | Implemented | `src/investment_research/obsidian/vault.py`, `Investment-Research-Vault/` |
| Security & AI Governance | Implemented | `src/investment_research/security/` (auth, RBAC, file validation, audit logs) |
| Testing (Pytest) | Implemented | `tests/` |
| Docker & CI | Implemented | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| Fine-Tuning (SFT/LoRA/QLoRA/Distillation) | Planned (M2) | Requires Google Colab Free GPU notebook & dataset pipeline |
| RAGAS / Full Ablation Benchmarks | Planned (M2) | Requires golden eval dataset + benchmark runs |
| LangSmith Tracing | Optional Ready | Env flags in `.env.example` (disabled by default) |
