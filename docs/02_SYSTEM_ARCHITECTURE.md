# 02 — System Architecture

## 1. Architectural Style
**Modular Monolith** optimised for local-first execution on 8 GB RAM with zero unnecessary background services.

```mermaid
flowchart TD
    U[Analyst / Researcher] --> FE[Streamlit Frontend]
    FE -->|REST JSON| API[FastAPI Backend /api/v1]
    API --> SVC[ResearchService]
    API --> SEC[Auth, RBAC, File & Prompt Guard]
    SVC --> ING[Ingestion Pipeline]
    SVC --> RAG[LangChain RAG Pipeline]
    SVC --> KG[Knowledge Graph - NetworkX]
    SVC --> OBS[Obsidian Vault Sync]
    ING --> SQL[(SQLite Metadata & Audit DB)]
    ING --> VEC[(ChromaDB Vector Store)]
    ING --> KG
    RAG --> HYB[Hybrid Retriever: Chroma + BM25 + RRF]
    RAG --> SLM[Ollama Client / qwen3:0.6b + Fallback]
    RAG --> CIT[Citation Verifier]
```

## 2. Document Ingestion Sequence
```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant ING as Ingestion Pipeline
    participant DB as SQLite
    participant CH as ChromaDB
    participant KG as NetworkX Graph

    U->>API: POST /api/v1/documents/upload
    API->>ING: Validate file & compute SHA-256
    ING->>DB: Check duplicate & create Document record
    ING->>ING: Parse pages/sections & extract metadata
    ING->>ING: Chunk with overlap
    ING->>DB: Persist DocumentChunks
    ING->>CH: Upsert embeddings & metadata
    ING->>KG: Extract entities & relationships
    API-->>U: 201 Created (doc_id, chunk_count, entities)
```

## 3. Grounded RAG Retrieval Sequence
```mermaid
sequenceDiagram
    participant U as User
    participant RAG as LangChain RAG Pipeline
    participant HYB as Hybrid Retriever
    participant SLM as Ollama SLM / Fallback
    participant CIT as Citation Verifier

    U->>RAG: Query + optional company/period filters
    RAG->>HYB: Dense (ChromaDB) + Sparse (BM25) + RRF
    HYB-->>RAG: Ranked evidence chunks
    RAG->>RAG: Wrap chunks in untrusted-data delimiters
    RAG->>SLM: Prompt + delimited context
    SLM-->>RAG: Answer draft with [C1], [C2] markers
    RAG->>CIT: Verify markers & compute grounding score
    CIT-->>U: Grounded answer + verified citations + abstention flag
```

## 4. Storage Separation
- **Source Documents:** `data/uploads/` (immutable originals)
- **Relational Metadata & Audit:** `data/investment_research.db` (SQLite, PostgreSQL-compatible SQLAlchemy models)
- **Vector Index:** `data/chroma_db/` (persistent ChromaDB, rebuildable from source)
- **Knowledge Graph:** `data/knowledge_graph.json` (NetworkX JSON, behind a Neo4j-ready interface)
- **Human Knowledge Workspace:** `Investment-Research-Vault/` (Obsidian Markdown)
