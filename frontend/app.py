"""Streamlit frontend for AI Investment Research Synthesis."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from frontend.api_client import APIRequestError, request_json

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_UPLOAD_SIZE_MB = 25
PAGES = [
    "Dashboard",
    "Document Library",
    "Research Chat",
    "Evidence Explorer",
    "Company Comparison",
    "Knowledge Graph",
    "Obsidian Second Brain",
    "RAG Evaluation",
    "Fine-Tuning & Dataset",
    "Audit & Governance",
    "Models & Settings",
]

st.set_page_config(
    page_title="Investment research",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _api_call(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    files: Any = None,
    timeout: float = 30.0,
) -> Any:
    try:
        return request_json(
            method,
            f"{API_BASE}{path}",
            params=params,
            json_body=json_body,
            files=files,
            timeout=timeout,
        )
    except APIRequestError as exc:
        st.error(str(exc))
        if exc.request_id:
            st.caption(f"Request ID: `{exc.request_id}`")
        st.stop()


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    return _api_call("GET", path, params=params)


def api_post(
    path: str,
    json_body: dict[str, Any] | None = None,
    files: Any = None,
    timeout: float = 60.0,
) -> Any:
    return _api_call("POST", path, json_body=json_body, files=files, timeout=timeout)


def api_delete(path: str) -> Any:
    return _api_call("DELETE", path)


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def show_table(rows: Any, accessible_name: str) -> None:
    st.dataframe(rows, hide_index=True, alt=accessible_name)


st.sidebar.title("Research synthesis")
st.sidebar.caption("Local-first investment intelligence")
page = st.sidebar.radio("Workspace", PAGES)
st.sidebar.divider()

sys_info = api_get("/api/v1/system/info")
ollama_info = sys_info.get("ollama", {})
st.sidebar.markdown("**System status**")
st.sidebar.success("Research API connected")
if ollama_info.get("available"):
    st.sidebar.success(f"Local model online · {ollama_info.get('active_model', 'Ollama')}")
else:
    st.sidebar.warning("Local model unavailable · extractive fallback active")
st.sidebar.caption(
    f"Embedding provider: {sys_info.get('embedding_provider', 'Unknown')} · "
    f"Environment: {sys_info.get('environment', 'Unknown')}"
)
if sys_info.get("auth_enabled"):
    st.sidebar.caption("Authentication is enabled.")
else:
    st.sidebar.caption("Local mode · authentication is disabled.")
st.sidebar.info(
    "Research synthesis only. Not financial advice. Verify material conclusions against primary sources."
)

# Dashboard
if page == "Dashboard":
    page_header(
        "Investment research dashboard",
        "A live overview of your indexed research, evidence base, and local services.",
    )

    st.subheader("Workspace activity")
    activity = st.columns(4)
    activity[0].metric("Indexed documents", sys_info.get("document_count", 0), border=True)
    activity[1].metric("Companies tracked", sys_info.get("company_count", 0), border=True)
    activity[2].metric("Evidence chunks", sys_info.get("vector_chunk_count", 0), border=True)
    activity[3].metric("Research queries", sys_info.get("query_count", 0), border=True)

    kg_info = sys_info.get("knowledge_graph", {})
    obsidian_info = sys_info.get("obsidian", {})
    st.subheader("Research services")
    services = st.columns(4)
    services[0].metric("Knowledge graph entities", kg_info.get("node_count", 0), border=True)
    services[1].metric("Detected contradictions", kg_info.get("contradiction_count", 0), border=True)
    services[2].metric("Obsidian notes", obsidian_info.get("note_count", 0), border=True)
    services[3].metric(
        "Local model",
        "Online" if ollama_info.get("available") else "Fallback mode",
        border=True,
    )
    st.caption(
        f"Active model: {ollama_info.get('active_model', 'Not configured')}. "
        "Fallback mode uses deterministic extractive synthesis when Ollama is unavailable."
    )

    st.subheader("Tracked companies")
    companies = sys_info.get("companies", [])
    if companies:
        with st.container(border=True):
            st.write(" · ".join(companies))
    else:
        st.info("Your library is empty. Add a source document to begin building an evidence base.")

    st.subheader("Recent research")
    history = api_get("/api/v1/research/history", params={"limit": 10})
    if history:
        show_table(history, "The ten most recent research queries and their synthesis status.")
    else:
        st.info("No research queries have been run yet.")

# Document library
elif page == "Document Library":
    page_header(
        "Document library",
        "Upload approved source formats, review indexing status, and manage indexed records.",
    )
    max_upload_size = int(sys_info.get("max_upload_size_mb", MAX_UPLOAD_SIZE_MB))
    st.subheader("Add a source document")
    uploaded = st.file_uploader(
        "Financial document",
        type=["pdf", "md", "txt", "csv"],
        help=f"PDF, Markdown, TXT, or CSV · maximum {max_upload_size} MB.",
    )
    if uploaded is not None:
        st.caption(f"{uploaded.name} · {uploaded.size / (1024 * 1024):.2f} MB")
        if uploaded.size > max_upload_size * 1024 * 1024:
            st.error(f"This file exceeds the configured {max_upload_size} MB upload limit.")
        elif st.button("Ingest and index document", type="primary"):
            with st.spinner("Extracting, indexing, and updating the knowledge graph…"):
                result = api_post(
                    "/api/v1/documents/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                )
            st.success(
                f"Indexed {result['filename']} · {result['chunk_count']} evidence chunks · "
                f"{result['kg_stats']['entities_added']} entities added."
            )
            st.rerun()

    st.subheader("Indexed sources")
    documents = api_get("/api/v1/documents")
    if documents:
        display_rows = [
            {
                "Document": document["filename"],
                "Company": document["company_name"],
                "Period": document["reporting_period"],
                "Type": document["document_type"],
                "Pages": document["page_count"],
                "Chunks": document["chunk_count"],
                "Status": document["processing_status"],
                "Document ID": document["document_id"],
            }
            for document in documents
        ]
        show_table(display_rows, "Indexed source documents, company, period, and processing status.")

        documents_by_id = {document["document_id"]: document for document in documents}
        selected_id = st.selectbox(
            "Select a document to delete",
            options=[""] + list(documents_by_id),
            format_func=lambda value: (
                "Choose a document"
                if not value
                else (
                    f"{documents_by_id[value]['filename']} · "
                    f"{documents_by_id[value]['company_name']} · "
                    f"{documents_by_id[value]['reporting_period']}"
                )
            ),
        )
        if selected_id:
            selected_document = documents_by_id[selected_id]
            st.warning(
                f"Deleting {selected_document['filename']} also removes its indexed chunks "
                "and knowledge-graph contributions."
            )
            confirmed = st.checkbox(
                f"I confirm permanent deletion of {selected_document['filename']}.",
                key=f"confirm_delete_{selected_id}",
            )
            if st.button("Delete selected document", disabled=not confirmed):
                api_delete(f"/api/v1/documents/{selected_id}")
                st.success("Document and associated indexed data deleted.")
                st.rerun()
    else:
        st.info("No sources are indexed yet. Upload a financial document to get started.")

# Research chat
elif page == "Research Chat":
    page_header(
        "Grounded research chat",
        "Ask questions against indexed sources. Review every citation before relying on a conclusion.",
    )
    available_companies = ["All companies"] + sys_info.get("companies", [])
    with st.form("research_query_form"):
        question = st.text_area(
            "Research question",
            placeholder="What were Meridian Cloud Technologies’ FY2025 revenue and operating margin?",
            height=100,
        )
        filters = st.columns(4)
        company_filter = filters[0].selectbox("Company", available_companies)
        retrieval_mode = filters[1].selectbox("Retrieval mode", ["hybrid", "dense", "sparse"])
        top_k = filters[2].slider("Evidence passages", min_value=1, max_value=15, value=5)
        use_llm = filters[3].checkbox(
            "Use local Ollama model",
            value=bool(ollama_info.get("available")),
            help="When unavailable, deterministic extractive synthesis remains available.",
        )
        submitted = st.form_submit_button("Synthesize evidence", type="primary")

    if submitted:
        if len(question.strip()) < 3:
            st.warning("Enter a research question with at least three characters.")
        else:
            payload = {
                "question": question.strip(),
                "company_filter": None if company_filter == "All companies" else company_filter,
                "retrieval_mode": retrieval_mode,
                "top_k": top_k,
                "use_llm": use_llm,
            }
            with st.spinner("Retrieving sources and verifying citations…"):
                result = api_post("/api/v1/research/query", json_body=payload)
            st.session_state["last_result"] = result
            st.session_state["last_company_filter"] = payload["company_filter"]
            st.session_state.pop("obsidian_preview", None)

    result = st.session_state.get("last_result")
    if result:
        st.subheader("Synthesized answer")
        if result["abstained"]:
            st.warning(result["answer"])
        else:
            st.markdown(result["answer"])

        metrics = st.columns(4)
        metrics[0].metric("Grounding score", f"{result['grounding_score']:.2f}", border=True)
        metrics[1].metric("Synthesis mode", result["model_used"], border=True)
        metrics[2].metric("Retrieval", result["retrieval_mode"], border=True)
        metrics[3].metric("Latency", f"{result['latency_ms']:.0f} ms", border=True)
        st.caption(result.get("disclaimer", "Research synthesis only. Human verification is required."))

        warnings = result.get("prompt_injection_warnings", [])
        if warnings:
            st.warning("Potential prompt-injection content was detected in retrieved evidence.")
        contradictions = result.get("contradictions", [])
        if contradictions:
            with st.expander(f"Review {len(contradictions)} potential contradiction(s)"):
                st.json(contradictions)

        st.subheader("Citations and supporting evidence")
        citations = result.get("citations", [])
        if citations:
            for citation in citations:
                citation_id = citation.get("citation_id", "Source")
                title = citation.get("document_title", "Untitled source")
                period = citation.get("reporting_period", "Period not specified")
                page_number = citation.get("page_number", "—")
                with st.expander(
                    f"[{citation_id}] {title} · {period} · page {page_number}"
                ):
                    st.markdown(citation.get("supporting_passage", "No passage supplied."))
                    st.caption(
                        f"Document ID: `{citation.get('document_id', 'unknown')}` · "
                        f"Chunk ID: `{citation.get('chunk_id', 'unknown')}` · "
                        f"Section: {citation.get('section', 'Not specified')} · "
                        f"Relevance: {citation.get('score', 0):.3f} · "
                        f"{'Verified' if citation.get('verified') else 'Unverified'}"
                    )
        else:
            st.info("No supporting passages were returned for this query.")

        st.subheader("Save to Obsidian")
        title_key = f"obsidian_title_{result['query_id']}"
        note_title = st.text_input(
            "Note title",
            value=result["question"][:60],
            key=title_key,
        )
        if st.button("Preview note before saving", key=f"preview_note_{result['query_id']}"):
            if len(note_title.strip()) < 2:
                st.warning("Enter a note title with at least two characters.")
            else:
                note_payload = {
                    "note_type": "research",
                    "title": note_title.strip(),
                    "question": result["question"],
                    "summary": result["answer"],
                    "company_name": st.session_state.get("last_company_filter"),
                    "citations": result["citations"],
                    "contradictions": result.get("contradictions", []),
                }
                with st.spinner("Preparing a non-destructive note preview…"):
                    preview = api_post("/api/v1/obsidian/preview", json_body=note_payload)
                st.session_state["obsidian_preview"] = {
                    "query_id": result["query_id"],
                    "payload": note_payload,
                    "markdown": preview["markdown"],
                    "target_path": preview["target_path"],
                }

        preview = st.session_state.get("obsidian_preview")
        if preview and preview["query_id"] == result["query_id"]:
            st.caption(f"Preview destination: `{preview['target_path']}`")
            st.code(preview["markdown"], language="markdown")
            reviewed = st.checkbox(
                "I reviewed this preview and want to save the note.",
                key=f"review_note_{result['query_id']}",
            )
            if st.button(
                "Save reviewed note",
                type="primary",
                disabled=not reviewed,
                key=f"save_note_{result['query_id']}",
            ):
                saved = api_post("/api/v1/obsidian/sync", json_body=preview["payload"])
                st.success(f"Note saved to {saved['target_path']}.")
                st.session_state.pop("obsidian_preview", None)

# Evidence explorer
elif page == "Evidence Explorer":
    page_header(
        "Evidence explorer",
        "Search indexed passages directly and inspect their source metadata.",
    )
    with st.form("evidence_search_form"):
        query = st.text_input(
            "Search indexed evidence",
            placeholder="Supplier concentration, operating margin, or reporting period",
        )
        search_options = st.columns(2)
        mode = search_options[0].selectbox("Search mode", ["hybrid", "semantic"])
        top_k = search_options[1].slider("Passages to return", 1, 15, 5)
        search_submitted = st.form_submit_button("Search evidence", type="primary")

    if search_submitted:
        if len(query.strip()) < 2:
            st.warning("Enter at least two characters to search.")
        else:
            endpoint = "/api/v1/search/hybrid" if mode == "hybrid" else "/api/v1/search/semantic"
            hits = api_post(endpoint, json_body={"query": query.strip(), "top_k": top_k})
            st.session_state["evidence_hits"] = hits
            st.session_state["evidence_query"] = query.strip()

    hits = st.session_state.get("evidence_hits", [])
    if st.session_state.get("evidence_query"):
        st.subheader(f"Results for “{st.session_state['evidence_query']}”")
        if not hits:
            st.info("No matching evidence was found.")
        for hit in hits:
            metadata = hit.get("metadata", {})
            filename = metadata.get("filename", "Unknown source")
            company = metadata.get("company_name", "Company not specified")
            period = metadata.get("reporting_period", "Period not specified")
            score = hit.get("score", hit.get("dense_score", 0))
            with st.expander(f"{filename} · {company} · {period} · relevance {score:.3f}"):
                st.markdown(hit.get("content", "No passage supplied."))
                st.caption(
                    f"Chunk ID: `{hit.get('chunk_id', 'unknown')}` · "
                    f"Page: {metadata.get('page_number', '—')} · "
                    f"Section: {metadata.get('section', 'Not specified')}"
                )

# Company comparison
elif page == "Company Comparison":
    page_header(
        "Company comparison",
        "Compare company-specific evidence summaries and review conflicts side by side.",
    )
    companies = sys_info.get("companies", [])
    if not companies:
        st.info("Index company sources before running a comparison.")
    else:
        with st.form("company_comparison_form"):
            selected_companies = st.multiselect(
                "Companies",
                companies,
                default=companies[:2],
                help="Choose one or more companies with indexed documents.",
            )
            topic = st.text_input(
                "Comparison focus",
                value="Revenue, operating margin, gross margin, risks, and outlook",
            )
            compare_submitted = st.form_submit_button("Compare evidence", type="primary")

        if compare_submitted:
            if not selected_companies:
                st.warning("Select at least one company.")
            elif not topic.strip():
                st.warning("Enter a comparison focus.")
            else:
                with st.spinner("Synthesizing comparable evidence…"):
                    comparison_data = api_post(
                        "/api/v1/research/compare",
                        json_body={"companies": selected_companies, "topic": topic.strip()},
                    )
                st.session_state["comparison_data"] = comparison_data

        comparison_data = st.session_state.get("comparison_data")
        if comparison_data:
            comparison_columns = st.columns(len(comparison_data["comparisons"]))
            for column, company_result in zip(
                comparison_columns, comparison_data["comparisons"]
            ):
                with column, st.container(border=True):
                    st.subheader(company_result["company"])
                    st.markdown(company_result["summary"])
                    company_conflicts = company_result.get("contradictions", [])
                    if company_conflicts:
                        st.warning(f"{len(company_conflicts)} potential metric conflict(s).")
                        st.json(company_conflicts)
                    company_citations = company_result.get("citations", [])
                    if company_citations:
                        with st.expander(f"Review {len(company_citations)} citation(s)"):
                            for citation in company_citations:
                                st.markdown(
                                    f"**[{citation['citation_id']}] "
                                    f"{citation['document_title']}** — "
                                    f"{citation['reporting_period']}, "
                                    f"page {citation['page_number']}"
                                )
                                st.caption(citation["supporting_passage"])

# Knowledge graph
elif page == "Knowledge Graph":
    page_header(
        "Knowledge graph",
        "Explore extracted companies, relationships, and cross-source metric conflicts.",
    )
    entities_tab, relationships_tab, contradictions_tab = st.tabs(
        ["Entities", "Relationships", "Contradictions"]
    )
    with entities_tab:
        entities = api_get("/api/v1/graph/entities")
        if entities:
            show_table(entities, "Financial entities extracted from the indexed documents.")
        else:
            st.info("No entities have been extracted yet.")
    with relationships_tab:
        relationships = api_get("/api/v1/graph/relationships")
        if relationships:
            show_table(relationships, "Relationships extracted between financial entities.")
        else:
            st.info("No relationships have been extracted yet.")
    with contradictions_tab:
        contradictions = api_get("/api/v1/graph/contradictions")
        if contradictions:
            st.json(contradictions)
        else:
            st.info("No potential contradictions are currently detected.")

# Obsidian second brain
elif page == "Obsidian Second Brain":
    page_header(
        "Obsidian second brain",
        "Review the configured local vault and notes generated from research workflows.",
    )
    status = api_get("/api/v1/obsidian/status")
    status_columns = st.columns(2)
    status_columns[0].metric("Notes in vault", status["note_count"], border=True)
    status_columns[1].metric("Vault status", "Available", border=True)
    st.caption(f"Vault path: `{status['vault_path']}`")
    notes = api_get("/api/v1/obsidian/notes")
    if notes:
        show_table(notes, "Notes currently present in the configured Obsidian vault.")
    else:
        st.info("The vault contains no research notes yet.")

# RAG evaluation
elif page == "RAG Evaluation":
    page_header(
        "RAG evaluation",
        "Compare dense, sparse, and hybrid retrieval against the versioned golden dataset.",
    )
    st.caption(
        "The benchmark reports retrieval quality and latency; results are diagnostic, "
        "not a guarantee of answer correctness."
    )
    with st.form("evaluation_form"):
        top_k = st.slider("Evidence passages per case", 1, 10, 5)
        evaluation_submitted = st.form_submit_button("Run retrieval benchmark", type="primary")
    if evaluation_submitted:
        with st.spinner("Running the retrieval benchmark…"):
            report = api_post(f"/api/v1/evaluation/run?top_k={top_k}")
        st.session_state["eval_report"] = report

    report = st.session_state.get("eval_report") or api_get("/api/v1/evaluation/results")
    if report and "modes" in report:
        rows = [
            {
                "Mode": mode.upper(),
                "Precision@K": metrics["precision_at_k"],
                "Recall@K": metrics["recall_at_k"],
                "MRR": metrics["mrr"],
                "nDCG@K": metrics["ndcg_at_k"],
                "Term coverage": metrics["term_coverage"],
                "Abstention accuracy": metrics["abstention_accuracy"],
                "Average latency (ms)": metrics["avg_latency_ms"],
            }
            for mode, metrics in report["modes"].items()
        ]
        show_table(rows, "Retrieval evaluation metrics by dense, sparse, and hybrid search mode.")
        with st.expander("Detailed per-case results"):
            st.json(report)
    else:
        st.info(report.get("message", "Run the benchmark after indexing sample documents."))

# Fine-tuning dataset
elif page == "Fine-Tuning & Dataset":
    page_header(
        "Fine-tuning and dataset",
        "Inspect the versioned SFT dataset manifest; training remains an optional external workflow.",
    )
    st.info(
        "Dataset preparation runs locally. Optional model training is performed separately "
        "using the documented Colab workflow."
    )
    manifest = api_get("/api/v1/finetuning/dataset")
    st.subheader("Dataset manifest")
    st.json(manifest)

# Audit and governance
elif page == "Audit & Governance":
    page_header(
        "Audit and governance",
        "Review recorded system actions and preserve human oversight of research conclusions.",
    )
    st.warning(
        "This platform produces research synthesis only — not investment advice. "
        "Verify material conclusions against primary filings."
    )
    events = api_get("/api/v1/audit/events", params={"limit": 50})
    if events:
        show_table(events, "Recent audit events, actors, actions, resources, and timestamps.")
    else:
        st.info("No audit events have been recorded.")

# Models and settings
elif page == "Models & Settings":
    page_header(
        "Models and settings",
        "Review active inference, embedding, authentication, and runtime configuration.",
    )
    models_info = api_get("/api/v1/models")
    model_columns = st.columns(2)
    model_columns[0].metric("Active model", models_info["active_model"], border=True)
    model_columns[1].metric(
        "Ollama status",
        "Online" if models_info["ollama_available"] else "Fallback mode",
        border=True,
    )
    if models_info.get("models"):
        show_table(models_info["models"], "Models available from the local Ollama service.")
    else:
        st.info("No local Ollama models were discovered. Extractive fallback remains available.")

    st.subheader("Runtime configuration")
    configuration = {
        "Application": sys_info.get("app_name"),
        "Environment": sys_info.get("environment"),
        "Embedding provider": sys_info.get("embedding_provider"),
        "Indexed vector chunks": str(sys_info.get("vector_chunk_count", 0)),
        "Authentication": "Enabled" if sys_info.get("auth_enabled") else "Disabled (local mode)",
        "Audit events": str(sys_info.get("audit_event_count", 0)),
    }
    st.table(
        configuration,
        border="horizontal",
        width="content",
        alt="Runtime configuration for the research application.",
    )
