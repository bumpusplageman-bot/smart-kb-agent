"""Intelligent document chunking with semantic awareness."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    """A chunk of text with position metadata."""

    text: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int

    @property
    def token_estimate(self) -> int:
        """Rough token count estimation (1 token ≈ 4 chars for English, 2 for CJK)."""
        cjk_count = sum(1 for c in self.text if "\u4e00" <= c <= "\u9fff")
        other_count = len(self.text) - cjk_count
        return cjk_count // 2 + other_count // 4


class DocumentChunker:
    """Split documents into overlapping chunks with semantic boundary detection."""

    # Semantic boundary patterns (ordered by priority)
    BOUNDARY_PATTERNS = [
        r"\n#{1,6}\s",        # Markdown headers
        r"\n\n\n+",           # Triple+ newlines
        r"\n\n",              # Double newlines (paragraph breaks)
        r"(?<=[.!?。！？])\s+",  # Sentence endings
        r"\n",                # Single newlines
    ]

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        strategy: str = "semantic",
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy = strategy

    def chunk_text(self, text: str, source: str = "") -> list[Chunk]:
        """Split text into chunks."""
        if self.strategy == "semantic":
            return self._semantic_chunk(text, source)
        else:
            return self._fixed_chunk(text, source)

    def _fixed_chunk(self, text: str, source: str) -> list[Chunk]:
        """Fixed-size chunking with overlap."""
        chunks = []
        start = 0
        idx = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=source,
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                    )
                )
                idx += 1

            start = end - self.overlap if end < len(text) else end

        return chunks

    def _semantic_chunk(self, text: str, source: str) -> list[Chunk]:
        """Semantic-aware chunking that respects paragraph/sentence boundaries."""
        chunks = []
        start = 0
        idx = 0

        while start < len(text):
            # Determine the end position
            if start + self.chunk_size >= len(text):
                end = len(text)
            else:
                # Try to find a semantic boundary near chunk_size
                end = self._find_best_boundary(
                    text, start, start + self.chunk_size
                )

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=source,
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                    )
                )
                idx += 1

            # Move forward with overlap
            if end >= len(text):
                break
            start = max(end - self.overlap, start + 1)

        return chunks

    def _find_best_boundary(self, text: str, start: int, target_end: int) -> int:
        """Find the best semantic boundary near the target end position."""
        search_start = max(start + self.chunk_size // 2, start)
        search_region = text[search_start:target_end]

        for pattern in self.BOUNDARY_PATTERNS:
            matches = list(re.finditer(pattern, search_region))
            if matches:
                # Use the last match in the search region
                last_match = matches[-1]
                return search_start + last_match.end()

        # Fallback: cut at target_end
        return target_end
