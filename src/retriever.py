"""Vector-based document retriever using FAISS."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunker import Chunk
from .embeddings import EmbeddingModel


@dataclass
class RetrievalResult:
    """A retrieval result with score."""

    chunk: Chunk
    score: float


class VectorRetriever:
    """FAISS-based vector retriever for semantic document search."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        index_path: str = "./data/vector_index",
        top_k: int = 5,
        score_threshold: float = 0.7,
    ):
        self.embedding_model = embedding_model
        self.index_path = index_path
        self.top_k = top_k
        self.score_threshold = score_threshold

        self._index = None
        self._chunks: list[Chunk] = []

        # Try to load existing index
        if Path(index_path).exists():
            self.load()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add document chunks to the vector index."""
        import faiss

        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = self.embedding_model.embed(texts)

        if self._index is None:
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Search for the most relevant chunks given a query."""
        import faiss

        if self._index is None or self._index.ntotal == 0:
            return []

        k = top_k or self.top_k
        k = min(k, self._index.ntotal)

        query_embedding = self.embedding_model.embed_single(query)
        query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        scores, indices = self._index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score < self.score_threshold:
                continue
            results.append(
                RetrievalResult(chunk=self._chunks[idx], score=float(score))
            )

        return results

    def save(self) -> None:
        """Save index and metadata to disk."""
        import faiss

        if self._index is None:
            return

        os.makedirs(self.index_path, exist_ok=True)

        # Save FAISS index
        faiss.write_index(
            self._index, os.path.join(self.index_path, "index.faiss")
        )

        # Save chunk metadata
        chunks_data = [
            {
                "text": c.text,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in self._chunks
        ]
        with open(
            os.path.join(self.index_path, "chunks.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        """Load index and metadata from disk."""
        import faiss

        index_file = os.path.join(self.index_path, "index.faiss")
        chunks_file = os.path.join(self.index_path, "chunks.json")

        if not os.path.exists(index_file) or not os.path.exists(chunks_file):
            return

        self._index = faiss.read_index(index_file)

        with open(chunks_file, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)

        self._chunks = [
            Chunk(
                text=c["text"],
                source=c["source"],
                chunk_index=c["chunk_index"],
                start_char=c["start_char"],
                end_char=c["end_char"],
            )
            for c in chunks_data
        ]

    @property
    def total_chunks(self) -> int:
        """Total number of indexed chunks."""
        return len(self._chunks)

    def clear(self) -> None:
        """Clear the index."""
        self._index = None
        self._chunks = []
