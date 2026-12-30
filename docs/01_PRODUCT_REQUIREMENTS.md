# 01 — Product Requirements Document (PRD)

## 1. Problem Statement
Investment analysts and portfolio managers process large volumes of fragmented, unstructured financial documents (annual reports, earnings transcripts, filings, analyst memos, news). Reading manually is slow, insights are scattered, claims are hard to trace back to exact passages, and prior research is rarely reused.

## 2. Target Personas
- **Investment Analyst (Persona A):** Searches filings, extracts KPIs, compares reporting periods, drafts cited memos.
- **Portfolio Manager (Persona B):** Reviews evidence-backed summaries, risk factors, and cross-company contradictions.
- **Research Associate (Persona C):** Organises ingested sources, maintains historical notes, validates metadata.
- **Individual Researcher (Persona D):** Maintains a linked Obsidian vault for persistent research memory.

## 3. Product Boundary & Disclaimer
This platform is a **financial research intelligence and synthesis tool**. It is **NOT** an autonomous trading system, portfolio manager, or licensed financial advisor. Human verification is required for all material investment decisions.

## 4. Functional Requirements (M1 Scope)
| ID | Requirement | Priority | Verification |
|---|---|---|---|
| FR-001 | Upload financial documents (PDF, MD, TXT, CSV) | M1 | API + Unit test |
| FR-002 | Extract text with page/section tracking | M1 | Ingestion unit test |
| FR-003 | Deduplicate documents via SHA-256 content hash | M1 | Integration test |
| FR-004 | Extract structured metadata (company, period, currency, doc type) | M1 | Unit test |
| FR-005 | Chunk text with configurable size and overlap | M1 | Unit test |
| FR-006 | Generate & persist embeddings in ChromaDB | M1 | Integration test |
| FR-007 | Sparse BM25 + dense vector hybrid retrieval (RRF) | M1 | Retrieval test |
| FR-008 | Generate grounded answers via LangChain Runnable + Ollama SLM | M1 | RAG integration test |
| FR-009 | CPU-safe extractive fallback when Ollama is offline | M1 | Integration test |
| FR-010 | Verify citations against indexed chunks & abstain when weak | M1 | Citation unit test |
| FR-011 | Cross-document synthesis & company/period comparison | M1 | API test |
| FR-012 | Extract financial entities, relationships & contradictions | M1 | KG unit test |
| FR-013 | Generate idempotent Obsidian notes with YAML frontmatter & wikilinks | M1 | Obsidian test |
| FR-014 | Preview Obsidian writes before saving & prevent silent overwrites | M1 | API test |
| FR-015 | Optional local auth (PBKDF2 + HMAC token + RBAC) | M1 | Security test |
| FR-016 | Prompt injection delimitation for untrusted document content | M1 | Security test |
| FR-017 | Audit logging for uploads, queries, and vault syncs | M1 | DB/API test |
| FR-018 | Consistent, accessible Streamlit workspace covering analyst workflows, service status, and safe action feedback | M1 | Manual/E2E verification |

## 5. Non-Functional Requirements
- **Hardware Fit:** Runs within 8 GB RAM Windows host without a dedicated GPU.
- **Zero Paid Dependency:** Core workflows require no paid API key.
- **Traceability:** Every factual claim links to a real `document_id`, `chunk_id`, `page_number`, and passage.
- **User experience:** Use clearly labeled, native controls; make system availability, errors, empty states, and destructive actions explicit; preserve citation and human-review context.
- **Security:** Path traversal prevention, strict upload extensions/sizes, untrusted-data prompt delimitation.
- **Modularity:** Clear separation of API, service, RAG, retrieval, KG, Obsidian, database, and security layers.
