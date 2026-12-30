# ADR-002: Storage, Vector DB, and Embedding Stack

## Status
Accepted

## Context
The project requires persistent vector search (ChromaDB), relational metadata, a knowledge graph, and CPU-compatible embeddings within 8 GB RAM.

## Decision
- **Relational DB:** SQLite via SQLAlchemy 2.x (upgradeable to PostgreSQL via `DATABASE_URL`).
- **Vector DB:** Persistent ChromaDB local client.
- **Knowledge Graph:** NetworkX with JSON persistence behind a repository interface (upgradeable to Neo4j).
- **Embeddings:** Configurable `EmbeddingProvider` supporting:
  1. `chroma_default` (lightweight ONNX `all-MiniLM-L6-v2`, no PyTorch required),
  2. `hash` (zero-download deterministic vector fallback for offline testing/CI),
  3. `ollama` (optional local Ollama embeddings).

## Consequences
- Core RAG works offline and on CPU without downloading multi-GB CUDA PyTorch wheels.
- Switching embedding providers triggers safe collection isolation/re-indexing.
