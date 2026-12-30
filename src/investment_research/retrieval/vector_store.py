"""Persistent ChromaDB vector store wrapper."""

from __future__ import annotations

from typing import Any

import chromadb

from investment_research.embeddings.provider import EmbeddingProvider


class ChromaVectorStore:
    """Thin persistent wrapper around ChromaDB with explicit embedding provider."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.persist_dir = persist_dir
        self.embedding_provider = embedding_provider
        self.collection_name = f"{collection_name}_{embedding_provider.name}"
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_provider": embedding_provider.name},
        )

    def upsert_chunks(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        embeddings = self.embedding_provider.embed_documents(texts)
        self._collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def search(
        self,
        query: str,
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        total = self._collection.count()
        if total == 0:
            return []
        q_emb = self.embedding_provider.embed_query(query)
        kwargs: dict[str, Any] = {
            "query_embeddings": [q_emb],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        items: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            # Cosine distance -> similarity in [-1, 1]
            sim = max(0.0, 1.0 - float(dist))
            items.append(
                {
                    "chunk_id": cid,
                    "content": doc,
                    "metadata": meta or {},
                    "dense_score": round(sim, 4),
                }
            )
        return items

    def get_all(self, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        results = self._collection.get(**kwargs)
        ids = results.get("ids", [])
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])
        return [
            {"chunk_id": cid, "content": doc, "metadata": meta or {}}
            for cid, doc, meta in zip(ids, docs, metas)
        ]
