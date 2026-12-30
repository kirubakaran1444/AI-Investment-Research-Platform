# 22 — Interview Guide (Singapore MNC GenAI / Applied AI Roles)

## 1. System Design: Explain your architecture in 60 seconds.
- **Junior:** It’s a FastAPI + Streamlit app that lets analysts upload financial reports, ask questions, get cited answers from ChromaDB + Ollama, and save notes to Obsidian.
- **Mid:** It’s a modular monolith optimised for 8 GB RAM CPU: ingestion validates and deduplicates documents via SHA-256, stores metadata in SQLite, chunks into persistent ChromaDB, fuses dense + BM25 via RRF, runs a LangChain `RunnableLambda` chain with citation verification and abstention, and links entities/contradictions in NetworkX.
- **Senior:** Every boundary is pluggable behind an interface (SQLite→PostgreSQL, NetworkX→Neo4j, hash/ONNX→bge/OpenAI embeddings, Ollama→vLLM/hosted APIs) with zero-leakage SFT/LoRA pipelines, prompt-injection delimitation, RBAC, audit logs, and MAS FEAT-aligned human oversight.

## 2. Why Hybrid Search (Dense + BM25 + RRF) over Dense-only?
Financial queries combine exact identifiers (`FY2025`, `MCT`, `14.2%`, `VaultEdge`) with semantic intent (*"supplier concentration risks"*). BM25 nails exact acronyms and numbers; dense vectors handle paraphrases. **Reciprocal Rank Fusion (RRF)** combines rankings without brittle score calibration.

## 3. Why both RAG and Fine-Tuning?
RAG keeps volatile facts fresh and traceable without retraining. Fine-tuning (SFT + LoRA/QLoRA) teaches a small 0.5B–1.5B model strict output schemas (JSON extraction, contradiction classification, abstention) so it runs cheaply and reliably on edge/CPU hardware.

## 4. Knowledge Graph vs. Vector Database?
Vector DB answers *"which passages sound similar?"*. Knowledge Graph answers *"what entities connect across filings, and do two documents report conflicting values for the same (company, metric, period, unit)?"*

## 5. How do you prevent hallucinations and prompt injection?
1. Wrap retrieved text in `<untrusted_evidence>` tags (escaping closing tags) and scan for override patterns.
2. Force inline `[C#]` citations verified against the actual retrieved chunk set.
3. Abstain explicitly when retrieval score is below threshold or evidence is absent.
4. Surface numeric contradictions rather than silently averaging conflicting filings.

## 6. SFT vs. LoRA vs. QLoRA?
- **SFT:** Full-weight supervised instruction tuning (highest VRAM).
- **LoRA:** Freezes base weights, trains low-rank adapters (`r=16`) — cuts trainable params drastically.
- **QLoRA:** Loads base model in 4-bit NF4 + double quantization + LoRA adapters — fits 0.5B–7B fine-tuning on a single free Colab T4 (16 GB VRAM).
