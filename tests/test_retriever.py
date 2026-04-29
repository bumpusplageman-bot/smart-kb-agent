"""Tests for VectorRetriever (mocked embeddings)."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from src.chunker import Chunk
from src.retriever import VectorRetriever


class TestVectorRetriever:
    """Test vector retriever with mocked embedding model."""

    def _make_mock_embedding_model(self, dim: int = 128):
        """Create a mock embedding model that returns random vectors."""
        model = MagicMock()

        def embed(texts):
            vecs = np.random.randn(len(texts), dim).astype(np.float32)
            # Normalize
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

        def embed_single(text):
            return embed([text])[0]

        model.embed = embed
        model.embed_single = embed_single
        return model

    def _make_chunks(self, n: int = 5) -> list[Chunk]:
        return [
            Chunk(
                text=f"This is test chunk number {i} with some content.",
                source=f"doc{i}.txt",
                chunk_index=i,
                start_char=i * 100,
                end_char=(i + 1) * 100,
            )
            for i in range(n)
        ]

    @pytest.fixture
    def retriever(self, tmp_path):
        model = self._make_mock_embedding_model()
        return VectorRetriever(
            embedding_model=model,
            index_path=str(tmp_path / "test_index"),
            top_k=3,
            score_threshold=0.0,  # Accept all for testing
        )

    def test_add_and_search(self, retriever):
        chunks = self._make_chunks(10)
        retriever.add_chunks(chunks)

        results = retriever.search("test query")
        assert len(results) <= 3  # top_k = 3
        assert all(r.score >= 0 for r in results)

    def test_empty_index_returns_empty(self, retriever):
        results = retriever.search("anything")
        assert len(results) == 0

    def test_save_and_load(self, tmp_path):
        model = self._make_mock_embedding_model()
        retriever = VectorRetriever(
            embedding_model=model,
            index_path=str(tmp_path / "persist_index"),
            top_k=3,
            score_threshold=0.0,
        )

        chunks = self._make_chunks(5)
        retriever.add_chunks(chunks)
        retriever.save()

        assert retriever.total_chunks == 5

        # Load into new retriever
        retriever2 = VectorRetriever(
            embedding_model=model,
            index_path=str(tmp_path / "persist_index"),
            top_k=3,
            score_threshold=0.0,
        )
        assert retriever2.total_chunks == 5

    def test_clear(self, retriever):
        chunks = self._make_chunks(3)
        retriever.add_chunks(chunks)
        assert retriever.total_chunks == 3

        retriever.clear()
        assert retriever.total_chunks == 0

    def test_total_chunks(self, retriever):
        assert retriever.total_chunks == 0
        retriever.add_chunks(self._make_chunks(7))
        assert retriever.total_chunks == 7
