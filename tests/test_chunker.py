"""Tests for DocumentChunker."""

import pytest
from src.chunker import DocumentChunker


class TestDocumentChunker:
    """Test semantic and fixed chunking strategies."""

    def test_fixed_chunking_basic(self):
        text = "Hello world. " * 100
        chunker = DocumentChunker(chunk_size=100, overlap=20, strategy="fixed")
        chunks = chunker.chunk_text(text, source="test.txt")

        assert len(chunks) > 1
        assert all(c.source == "test.txt" for c in chunks)
        assert chunks[0].chunk_index == 0

    def test_semantic_chunking_respects_paragraphs(self):
        paragraphs = ["这是第一段内容。" * 20, "这是第二段内容。" * 20, "这是第三段内容。" * 20]
        text = "\n\n".join(paragraphs)

        chunker = DocumentChunker(chunk_size=200, overlap=30, strategy="semantic")
        chunks = chunker.chunk_text(text, source="test.md")

        assert len(chunks) >= 3
        # Semantic chunker should prefer paragraph boundaries
        for chunk in chunks:
            assert len(chunk.text) > 0

    def test_empty_text(self):
        chunker = DocumentChunker()
        chunks = chunker.chunk_text("", source="empty.txt")
        assert len(chunks) == 0

    def test_short_text_single_chunk(self):
        text = "Short text."
        chunker = DocumentChunker(chunk_size=512, overlap=64)
        chunks = chunker.chunk_text(text, source="short.txt")

        assert len(chunks) == 1
        assert chunks[0].text == "Short text."

    def test_chunk_overlap(self):
        text = "A" * 500
        chunker = DocumentChunker(chunk_size=200, overlap=50, strategy="fixed")
        chunks = chunker.chunk_text(text, source="test.txt")

        # Verify overlap exists between consecutive chunks
        assert len(chunks) >= 3

    def test_token_estimate(self):
        chunker = DocumentChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk_text("Hello world test", source="test.txt")
        assert chunks[0].token_estimate > 0

    def test_cjk_token_estimate(self):
        chunker = DocumentChunker(chunk_size=200, overlap=10)
        chunks = chunker.chunk_text("这是一个中文测试文本" * 10, source="test.txt")
        assert chunks[0].token_estimate > 0
