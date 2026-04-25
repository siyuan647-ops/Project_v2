"""Embedding service for memory system.

Simple embedding implementation using sentence-transformers or fallback to hash-based embeddings.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Try to use sentence-transformers, fallback to hash-based if not available
try:
    from sentence_transformers import SentenceTransformer
    _model = None
    _has_sentence_transformers = True
except ImportError:
    _has_sentence_transformers = False
    logger.warning("sentence-transformers not available, using hash-based embeddings")


class EmbeddingService:
    """Service for generating text embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimensions: int = 384):
        self.model_name = model_name
        self.dimensions = dimensions
        self._model: Any = None

        if _has_sentence_transformers:
            try:
                self._model = SentenceTransformer(model_name)
                logger.info(f"[EmbeddingService] Loaded model: {model_name}")
            except Exception as e:
                logger.warning(f"[EmbeddingService] Failed to load model: {e}")
                self._model = None

    async def encode(self, text: str) -> list[float]:
        """Generate embedding for text.

        Args:
            text: Input text to encode

        Returns:
            List of floats representing the embedding vector
        """
        if not text:
            return [0.0] * self.dimensions

        if self._model is not None:
            # Use sentence-transformers
            import numpy as np
            embedding = self._model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        else:
            # Fallback: hash-based embedding
            return self._hash_embedding(text)

    def _hash_embedding(self, text: str) -> list[float]:
        """Generate deterministic embedding from text hash.

        This is a fallback when sentence-transformers is not available.
        Not as semantically meaningful but consistent.
        """
        # Use multiple hash algorithms for better distribution
        hash1 = hashlib.md5(text.encode()).hexdigest()
        hash2 = hashlib.sha256(text.encode()).hexdigest()

        # Convert to float values
        combined = hash1 + hash2
        chunk_size = len(combined) // self.dimensions

        embedding = []
        for i in range(self.dimensions):
            start = i * chunk_size
            end = start + chunk_size if i < self.dimensions - 1 else len(combined)
            chunk = combined[start:end]
            # Convert hex chunk to float between -1 and 1
            val = int(chunk, 16) / (16 ** len(chunk) - 1) * 2 - 1
            embedding.append(float(val))

        return embedding

    async def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of embedding vectors
        """
        if self._model is not None:
            import numpy as np
            embeddings = self._model.encode(texts, convert_to_numpy=True)
            return [e.tolist() for e in embeddings]
        else:
            return [await self.encode(text) for text in texts]


# Global instance
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """Get the global embedding service instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def set_embedding_service(service: EmbeddingService) -> None:
    """Set the global embedding service instance (for testing)."""
    global _embedding_service
    _embedding_service = service
