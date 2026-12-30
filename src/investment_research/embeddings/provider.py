"""Configurable embedding providers optimised for CPU and 8 GB RAM."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class EmbeddingProvider(ABC):
    """Interface for pluggable embedding backends."""

    name: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashEmbeddingProvider(EmbeddingProvider):
    """Zero-download deterministic signed hashing vectorizer (offline & CI safe)."""

    name = "hash"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        # Include unigrams and bigrams for better financial phrase matching
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dimension
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Optional local Ollama embedding backend."""

    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.dimension = 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for text in texts:
                resp = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                resp.raise_for_status()
                vec = resp.json()["embedding"]
                self.dimension = len(vec)
                vectors.append(vec)
        return vectors


class ChromaOnnxEmbeddingProvider(EmbeddingProvider):
    """Lightweight ONNX all-MiniLM-L6-v2 via ChromaDB (no PyTorch required)."""

    name = "chroma_default"
    dimension = 384

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]


def build_embedding_provider(
    provider_name: str,
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_model: str = "nomic-embed-text",
) -> EmbeddingProvider:
    key = provider_name.lower().strip()
    if key == "chroma_default":
        return ChromaOnnxEmbeddingProvider()
    if key == "ollama":
        return OllamaEmbeddingProvider(base_url=ollama_base_url, model=ollama_model)
    return HashEmbeddingProvider()
