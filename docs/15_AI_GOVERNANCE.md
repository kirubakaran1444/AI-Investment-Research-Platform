# 15 — AI Governance & MAS FEAT Alignment

Designed with awareness of **Singapore MAS FEAT** (Fairness, Ethics, Accountability, Transparency) principles for financial AI systems:

- **Intended Use:** Assisted financial document retrieval, cross-document comparison, contradiction flagging, and structured note-taking.
- **Prohibited Use:** Autonomous trading, automated portfolio allocation, or unverified client-facing investment advice.
- **Accountability & Human Oversight:** Mandatory human verification disclaimer on every API response, Streamlit view, and generated Obsidian note.
- **Transparency:** Every synthesized answer exposes model name, retrieval mode, latency, grounding score, and verifiable `[C#]` source passages with page/section metadata.
- **Data Privacy:** Local-first storage (SQLite, ChromaDB, NetworkX, Obsidian). Zero external API calls required; LangSmith tracing is opt-in and disabled by default.
- **Auditability:** Persistent `audit_events` table and `research_queries` history with SHA-256 document/dataset hashing.
