# 06 — Advanced RAG Engineering

## Pipeline Architecture
1. **Structure-Aware Chunking:** Splits Markdown headings, PDF pages, and text paragraphs with configurable `CHUNK_SIZE=700` and `CHUNK_OVERLAP=120`, preserving `page_number`, `section`, `company_name`, and `reporting_period`.
2. **Pluggable Embeddings:**
   - `hash`: Zero-download deterministic signed hashing vectorizer (unigrams + bigrams, 384-d) for offline CI/testing.
   - `chroma_default`: Lightweight ONNX `all-MiniLM-L6-v2` via ChromaDB (~80 MB, no PyTorch required).
   - `ollama`: Optional local Ollama embeddings (`nomic-embed-text`).
   - Switching providers isolates Chroma collections by provider name (`{collection}_{provider}`) to prevent dimension mismatches.
3. **Hybrid Retrieval (RRF):** Combines ChromaDB cosine dense retrieval with pure-Python Okapi BM25 sparse retrieval using Reciprocal Rank Fusion (`rrf_k = 60`).
4. **LangChain Orchestration:** `RunnableLambda` pipeline stages: `_retrieve_step -> _guard_and_prompt_step -> _generate_and_verify_step`.
5. **Citation Verification & Abstention:** Verifies every `[C#]` tag against retrieved chunks, computes grounding score, and abstains cleanly when no supporting evidence exists.

## Running the Ablation Benchmark
```powershell
# Via API (after ingesting sample docs):
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/api/v1/evaluation/run?top_k=5"
```
Reports `Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, `term_coverage`, `abstention_accuracy`, and `avg_latency_ms` across `dense`, `sparse`, and `hybrid` modes.
