# AI Investment Research Synthesis
## Enterprise-Oriented, Local-First GenAI Engineering Platform

An end-to-end **Buy-Side Investment Research Intelligence** platform built for **local-first execution on 8 GB RAM (CPU-only)** with **no paid API dependency**. Designed as a flagship portfolio project for **GenAI / Applied AI Engineer** roles.

> **Disclaimer:** Research synthesis tool only. It is **not** a financial advisor, trading system, or portfolio manager. All material financial conclusions require human verification against primary filings.

---

## 🚀 How to Run This Project in VS Code (Exact Copy-Paste Instructions)

If you open this folder in **VS Code** (or ask a VS Code AI assistant to run it), follow these exact steps:

### Prompt You Can Paste Directly to VS Code Chat / Assistant
> Open this workspace and run the project step by step:
> 1. Run `.\scripts\setup.ps1` (creates `.venv` with Python 3.12, installs `requirements.txt` + package, copies `.env.example` to `.env`, and ingests all synthetic sample financial documents into SQLite, ChromaDB, and the NetworkX Knowledge Graph).
> 2. Run `.\.venv\Scripts\python.exe training\scripts\prepare_dataset.py` to generate the versioned SFT/LoRA JSONL dataset & SHA-256 manifest.
> 3. Run `.\.venv\Scripts\python.exe -m pytest` to verify all unit, integration, and security tests pass.
> 4. Start the FastAPI backend (`.\.venv\Scripts\python.exe -m uvicorn investment_research.api.main:app --host 127.0.0.1 --port 8000`) and Streamlit frontend (`.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501`) — or simply run `.\scripts\start.ps1`.
> 5. Verify `http://127.0.0.1:8000/health` returns `{"status": "ok"}`, then open `http://127.0.0.1:8501` in the browser.

### Manual Windows PowerShell Commands
```powershell
# 1. Setup virtual environment, install deps, and ingest sample docs
.\scripts\setup.ps1

# 2. (Optional) Generate SFT/LoRA fine-tuning dataset splits (CPU-safe)
.\.venv\Scripts\python.exe training\scripts\prepare_dataset.py

# 3. Run automated test suite
.\.venv\Scripts\python.exe -m pytest

# 4. Launch FastAPI + Streamlit
.\scripts\start.ps1

# 5. Check API & Ollama health
.\scripts\health_check.ps1
```

### Live URLs
- **Streamlit Research App:** http://127.0.0.1:8501
- **FastAPI Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

### Analyst UI and operational feedback
- The Streamlit workspace keeps all 11 analyst areas available and uses a consistent light theme and native, keyboard-operable controls.
- The sidebar reports API connectivity, local-model availability, and whether extractive fallback is active. API failures include a safe message and request ID when the backend provides one.
- Document ingestion displays the configured file-size limit; permanent deletion requires explicit confirmation.
- Research notes can be previewed and reviewed before they are written to the Obsidian vault. Research answers keep their source passages, citation identifiers, and human-verification disclaimer visible.

### VS Code One-Click Tasks & Debuggers
Pre-configured in `.vscode/tasks.json` and `.vscode/launch.json`:
- `Terminal → Run Task... → Setup Environment & Sample Data (Windows)`
- `Terminal → Run Task... → Start Full App (FastAPI + Streamlit)`
- `Terminal → Run Task... → Run Pytest Suite`
- `Run and Debug → 1. Start FastAPI Backend` / `2. Start Streamlit Frontend`

### Optional: Local Ollama Setup (8 GB RAM Friendly)
This project defaults to `qwen3:0.6b` (522 MB) so it runs smoothly on 8 GB RAM CPU. If Ollama is offline, the app **automatically falls back to deterministic extractive synthesis** so every workflow still works.
```powershell
ollama pull qwen3:0.6b
```

### Optional: Docker Compose
```powershell
docker compose up --build
```

---

## Architecture Overview
```mermaid
flowchart TD
    U[Analyst / PM] --> FE[Streamlit UI - 11 Views]
    FE -->|REST JSON| API[FastAPI Backend /api/v1]
    API --> SEC[PBKDF2 + HMAC-JWT + RBAC + Prompt Guard]
    API --> SVC[ResearchService]
    SVC --> ING[Ingestion Pipeline: PDF/MD/TXT/CSV]
    SVC --> RAG[LangChain Runnable RAG Pipeline]
    SVC --> KG[NetworkX Knowledge Graph + Contradictions]
    SVC --> OBS[Obsidian Second Brain Vault]
    SVC --> EVAL[Ablation Eval: P@K, R@K, MRR, nDCG]
    SVC --> FT[SFT/LoRA Dataset & Colab Free Pipeline]
    ING --> SQL[(SQLite / PostgreSQL-ready)]
    ING --> VEC[(ChromaDB Persistent Vectors)]
    ING --> KG
    RAG --> HYB[Hybrid Retriever: Chroma + BM25 + RRF]
    RAG --> SLM[Ollama qwen3:0.6b + Extractive Fallback]
    RAG --> CIT[Citation Verifier & Abstention]
```

## Key Enterprise Capabilities
| Subsystem | Implementation | Location |
|---|---|---|
| **Ingestion & Metadata** | PDF/MD/TXT/CSV parsing, SHA-256 dedup, section/page tracking, overlapping chunking | `src/investment_research/ingestion/` |
| **Vector Store & Embeddings** | Persistent **ChromaDB** + pluggable `EmbeddingProvider` (`hash`, `chroma_default` ONNX, `ollama`) | `src/investment_research/embeddings/`, `retrieval/` |
| **Hybrid RAG & LangChain** | `RunnableLambda` orchestration, Dense + Okapi BM25 + RRF fusion, metadata filtering, citation checks, abstention | `src/investment_research/rag/`, `citations/` |
| **Knowledge Graph** | **NetworkX** multi-digraph (companies, executives, suppliers, competitors, subsidiaries, metrics) + numeric **contradiction detection** | `src/investment_research/knowledge_graph/` |
| **Local SLM & Fallback** | Ollama HTTP client (`qwen3:0.6b` default) + `<think>` cleanup + extractive CPU fallback | `src/investment_research/slm/` |
| **Fine-Tuning (Colab Free)** | Versioned zero-leakage SFT/LoRA/QLoRA JSONL dataset builder, SHA-256 manifest, T4 training script & notebook | `training/`, `notebooks/finetuning_colab.ipynb` |
| **Obsidian Second Brain** | 12-folder vault, YAML frontmatter, `[[wikilinks]]`, preview-before-write, protects user-authored notes | `src/investment_research/obsidian/`, `Investment-Research-Vault/` |
| **Security & Governance** | PBKDF2 hashing, HMAC-JWT, RBAC (`viewer`/`researcher`/`admin`), path traversal guard, prompt-injection delimitation, SQLite audit log | `src/investment_research/security/`, `database/` |
| **RAG Evaluation & Ablation** | Golden dataset (`data/evaluation/golden_dataset.json`) + `Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, abstention accuracy | `src/investment_research/evaluation/` |
| **Frontend (Streamlit)** | 11-view analyst workspace with consistent theme, service status, accessible data tables, evidence-first research, reviewed Obsidian previews, and confirmed document deletion | `frontend/app.py`, `.streamlit/config.toml` |
| **CI/CD & API Testing** | GitHub Actions (`ruff` + `pytest`), Dockerfile, Docker Compose, Postman collection | `.github/`, `Dockerfile`, `postman/` |

## Core API Endpoints (`/api/v1`)
- `GET /health`, `GET /ready`, `GET /api/v1/system/info`
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`
- `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/chunks`, `DELETE /api/v1/documents/{id}`
- `POST /api/v1/research/query`, `POST /api/v1/research/compare`, `GET /api/v1/research/history`
- `POST /api/v1/search/semantic`, `POST /api/v1/search/hybrid`
- `GET /api/v1/graph/entities`, `GET /api/v1/graph/relationships`, `GET /api/v1/graph/contradictions`, `POST /api/v1/graph/query`
- `GET /api/v1/models`, `POST /api/v1/models/select`
- `GET /api/v1/obsidian/status`, `GET /api/v1/obsidian/notes`, `POST /api/v1/obsidian/preview`, `POST /api/v1/obsidian/sync`
- `POST /api/v1/evaluation/run`, `GET /api/v1/evaluation/results`
- `GET /api/v1/audit/events`, `GET /api/v1/finetuning/dataset`

## 5-Minute Recruiter Demo Script
1. **Minute 1:** Show Dashboard & Document Library (`meridian_cloud_fy2024/2025`, `apex_semiconductors`, `internal_analyst_memo`).
2. **Minute 2:** Ask *"What was Meridian Cloud Technologies revenue and operating margin in FY2025?"* in **Research Chat** — show inline `[C#]` citations and grounding score.
3. **Minute 3:** Open **Knowledge Graph → Contradictions** to show the automated detection of the `14.2%` broker flash note vs. `17.0%` audited FY2025 operating margin.
4. **Minute 4:** Click **Save Research Note to Obsidian** and open the generated Markdown note with YAML frontmatter and `[[wikilinks]]`.
5. **Minute 5:** Run **RAG Evaluation & Ablation** (Dense vs Sparse vs Hybrid) and open `notebooks/finetuning_colab.ipynb` to discuss SFT/LoRA/QLoRA trade-offs.

## Complete Documentation
- [01 — Product Requirements](docs/01_PRODUCT_REQUIREMENTS.md)
- [02 — System Architecture](docs/02_SYSTEM_ARCHITECTURE.md)
- [03 — Obsidian Second Brain](docs/03_OBSIDIAN_SECOND_BRAIN.md)
- [06 — Advanced RAG Engineering](docs/06_ADVANCED_RAG.md)
- [10 — Fine-Tuning & SLM Customization](docs/10_FINE_TUNING.md)
- [14 — Security Architecture](docs/14_SECURITY.md)
- [15 — AI Governance & MAS FEAT Alignment](docs/15_AI_GOVERNANCE.md)
- [22 — Interview Guide (Singapore MNC Roles)](docs/22_INTERVIEW_GUIDE.md)
- [23 — Skills Traceability Matrix](docs/23_SKILLS_TRACEABILITY.md)
- [Final Engineering Audit](docs/FINAL_ENGINEERING_AUDIT.md)
