"""Embedding model wrapper with multi-provider support."""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx
import numpy as np


@dataclass
class EmbeddingConfig:
    """Embedding configuration."""

    provider: str = "openai"
    model: str = "text-embedding-3-small"
    api_key: str = ""
    dimension: int = 1536


class EmbeddingModel:
    """Generate text embeddings using OpenAI or HuggingFace models."""

    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or EmbeddingConfig()
        if not self.config.api_key:
            self.config.api_key = os.getenv("OPENAI_API_KEY", "")
        self._client = httpx.Client(timeout=60.0)
        self._local_model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if self.config.provider == "openai":
            return self._embed_openai(texts)
        elif self.config.provider == "huggingface":
            return self._embed_huggingface(texts)
        else:
            raise ValueError(f"Unknown embedding provider: {self.config.provider}")

    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.embed([text])[0]

    def _embed_openai(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API."""
        # Process in batches of 100
        all_embeddings = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._client.post(
                "https://api.openai.com/v1/embeddings",
                json={
                    "input": batch,
                    "model": self.config.model,
                },
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data = response.json()

            batch_embeddings = [item["embedding"] for item in data["data"]]
            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings, dtype=np.float32)

    def _embed_huggingface(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings using local HuggingFace model."""
        if self._local_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required: "
                    "pip install sentence-transformers"
                )
            self._local_model = SentenceTransformer(self.config.model)

        embeddings = self._local_model.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        )
        return np.array(embeddings, dtype=np.float32)

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()
