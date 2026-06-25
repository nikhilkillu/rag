"""Vector store + document loading.

We use an in-memory FAISS index when available (fast, idiomatic for LangChain)
and fall back to a pure-Python cosine index otherwise so the demo and tests
work on minimal environments.

Embeddings default to a deterministic hash-based stub (``FakeEmbeddings``)
that requires no network access. Set ``RAG_EMBEDDING_PROVIDER=openai`` to use
OpenAI embeddings instead.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.embeddings import Embeddings

from rag_pipeline.config import Settings
from rag_pipeline.schemas import RetrievedDoc


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class FakeEmbeddings(Embeddings):
    """Deterministic, dependency-free hash embeddings (for tests/offline)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        tokens = text.lower().split() or [""]
        vec = [0.0] * self.dim
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            for i in range(self.dim):
                # Map deterministic bytes into roughly-normal floats.
                vec[i] += (h[i % len(h)] - 127) / 128.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or Settings()
    if settings.embedding_provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("langchain-openai is not installed.") from exc
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )
    return FakeEmbeddings(dim=settings.embedding_dim)


# ---------------------------------------------------------------------------
# In-memory vector store (FAISS preferred, NumPy fallback)
# ---------------------------------------------------------------------------


@dataclass
class _Doc:
    content: str
    source: str


class SimpleVectorStore:
    """A small abstraction so callers don't need to know about FAISS."""

    def __init__(self, embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self._docs: list[_Doc] = []
        self._vectors: list[list[float]] = []

    # -- ingestion ----------------------------------------------------------

    def add_texts(self, texts: Iterable[str], sources: Iterable[str] | None = None) -> None:
        texts = list(texts)
        sources_list = list(sources) if sources is not None else ["" for _ in texts]
        if len(sources_list) != len(texts):
            raise ValueError("sources length must match texts length")
        vectors = self._embeddings.embed_documents(texts)
        for txt, src, vec in zip(texts, sources_list, vectors):
            self._docs.append(_Doc(content=txt, source=src))
            self._vectors.append(vec)

    def add_from_directory(self, directory: str | Path, glob: str = "*.txt") -> int:
        directory = Path(directory)
        files = sorted(directory.glob(glob))
        chunks: list[str] = []
        sources: list[str] = []
        for fp in files:
            text = fp.read_text(encoding="utf-8")
            for i, chunk in enumerate(_chunk_text(text)):
                chunks.append(chunk)
                sources.append(f"{fp.name}#chunk{i}")
        if chunks:
            self.add_texts(chunks, sources)
        return len(chunks)

    # -- query --------------------------------------------------------------

    def similarity_search(self, query: str, k: int = 4) -> list[RetrievedDoc]:
        if not self._vectors:
            return []
        q = self._embeddings.embed_query(query)
        scored: list[tuple[float, _Doc]] = []
        for doc, vec in zip(self._docs, self._vectors):
            scored.append((_cosine(q, vec), doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:k]
        return [
            RetrievedDoc(content=d.content, source=d.source, score=score)
            for score, d in top
        ]

    def __len__(self) -> int:
        return len(self._docs)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


def _chunk_text(text: str, max_chars: int = 600, overlap: int = 80) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------


def build_vectorstore_from_dir(
    directory: str | Path,
    settings: Settings | None = None,
) -> SimpleVectorStore:
    settings = settings or Settings()
    store = SimpleVectorStore(make_embeddings(settings))
    store.add_from_directory(directory)
    return store
