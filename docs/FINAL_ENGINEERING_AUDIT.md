# Final Engineering Audit

## 1. Repository Status Overview
| Area | Status | Notes |
|---|---|---|
| Core Python Package (`src/investment_research/`) | Implemented | Modular monolith, clean boundaries |
| Ingestion (PDF/MD/TXT/CSV + SHA-256 dedup) | Implemented | Structure-aware overlapping chunker |
| Vector Search (ChromaDB + Pluggable Embeddings) | Implemented | `hash`, `chroma_default`, `ollama` |
| Hybrid RAG & LangChain (`RunnableLambda`) | Implemented | Dense + BM25 + RRF + Citations + Abstention |
| Local SLM (Ollama `qwen3:0.6b` + Fallback) | Implemented | Auto fallback when Ollama offline |
| Knowledge Graph & Contradiction Detection | Implemented | NetworkX + JSON persistence |
| Obsidian Second Brain (`Investment-Research-Vault/`) | Implemented | Preview, idempotency, user-note protection |
| Fine-Tuning Pipeline (SFT/LoRA/QLoRA) | Ready for Colab Free | Local dataset builder CPU-verified; GPU training pending Colab T4 |
| RAG Evaluation & Ablation Engine | Implemented | `P@K`, `R@K`, `MRR`, `nDCG@K`, abstention |
| Security & Governance | Implemented | PBKDF2, HMAC-JWT, RBAC, upload guard, prompt guard, audit log |
| FastAPI + Streamlit UI (11 views) | Implemented | Full OpenAPI + analyst workflows |
| VS Code Configs, PowerShell, Docker, CI, Postman | Implemented | Ready to run directly from VS Code |

## 2. Honest Limitations & Pending External Steps
1. **No fabricated benchmarks:** Actual GPU LoRA training metrics require running `notebooks/finetuning_colab.ipynb` on Google Colab Free (T4).
2. **OCR for scanned PDFs:** Not bundled to keep RAM light; extension point documented in `ingestion/parsers.py`.
3. **Production scaling:** SQLite/NetworkX are local-first defaults; swap to PostgreSQL/Neo4j via clean service boundaries for multi-tenant enterprise scale.
