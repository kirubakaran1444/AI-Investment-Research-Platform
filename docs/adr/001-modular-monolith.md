# ADR-001: Modular Monolith Architecture

## Status
Accepted

## Context
The target environment is a single local Windows machine with 8 GB RAM and no dedicated GPU. Microservices would add orchestration overhead, duplicated memory footprint, and unnecessary operational complexity.

## Decision
Build a clean **modular monolith** in Python (`src/investment_research/`) with strict module boundaries between API, services, security, ingestion, embeddings, retrieval, RAG, citations, SLM, knowledge graph, Obsidian, and database layers.

## Consequences
- Low memory footprint and fast local startup.
- Clean interfaces allow future extraction of vector, graph (Neo4j), SQL (PostgreSQL), or model serving services.
