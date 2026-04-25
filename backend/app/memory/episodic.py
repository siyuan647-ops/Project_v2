"""Episodic memory management - User-specific long-term memory with forgetting curve.

Implements Ebbinghaus forgetting curve and hybrid retrieval.
"""

from __future__ import annotations

import math
import uuid
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from app.storage import store
from app.memory.embeddings import get_embedding_service

logger = logging.getLogger(__name__)


@dataclass
class EpisodicMemoryEntry:
    """A single episodic memory entry."""
    id: uuid.UUID
    user_id: str
    memory_type: str  # 'preference', 'risk_attitude', 'sector_preference', 'decision', 'background', 'taboo'
    content: str
    importance: float  # 0-1, base importance
    current_weight: float  # after forgetting curve
    created_at: datetime
    last_accessed: datetime
    access_count: int
    source: str  # 'agent_active', 'reflection', 'explicit'
    confidence: float
    conversation_id: str | None = None


class EpisodicMemoryManager:
    """Manages user-specific episodic memories with forgetting curve."""

    # Memory type configurations
    MEMORY_TYPE_CONFIG = {
        "preference": {"base_importance": 0.8, "decay_days": 90},
        "risk_attitude": {"base_importance": 0.9, "decay_days": 180},
        "sector_preference": {"base_importance": 0.7, "decay_days": 60},
        "decision": {"base_importance": 0.6, "decay_days": 30},
        "background": {"base_importance": 0.75, "decay_days": 365},
        "taboo": {"base_importance": 0.95, "decay_days": 365},
    }

    async def write_memory(
        self,
        user_id: str,
        content: str,
        memory_type: str,
        confidence: float = 0.8,
        source: str = "agent_active",
        conversation_id: str | None = None
    ) -> uuid.UUID:
        """Write a new episodic memory."""

        # Generate embedding
        emb_service = get_embedding_service()
        embedding = await emb_service.encode(content)

        # Check for conflicts (semantic similarity > 0.95)
        existing = await self._find_similar(user_id, embedding, threshold=0.95)
        if existing:
            logger.info(f"[EpisodicMemory] Similar memory exists, merging: {existing.id}")
            await self._merge_memory(existing.id, content)
            return existing.id

        # Calculate importance and expiry
        config = self.MEMORY_TYPE_CONFIG.get(memory_type, {"base_importance": 0.5, "decay_days": 90})
        importance = config["base_importance"] * confidence
        expires_at = datetime.utcnow() + timedelta(days=config["decay_days"])

        memory_id = uuid.uuid4()

        # Insert to database
        async with store.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO episodic_memories (
                    id, user_id, memory_type, content, embedding,
                    importance, current_weight, source, confidence,
                    expires_at, conversation_id
                ) VALUES ($1, $2, $3, $4, $5, $6, $6, $7, $8, $9, $10)
                """,
                memory_id, user_id, memory_type, content, embedding,
                importance, source, confidence, expires_at, conversation_id
            )

        logger.info(f"[EpisodicMemory] Created: {memory_id} ({memory_type})")
        return memory_id

    async def retrieve_relevant(
        self,
        user_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        min_weight: float = 0.1
    ) -> list[EpisodicMemoryEntry]:
        """Retrieve relevant memories using hybrid scoring."""

        now = datetime.utcnow()

        # Fetch candidates using vector similarity
        async with store.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, user_id, memory_type, content, importance,
                       current_weight, created_at, last_accessed, access_count,
                       source, confidence, conversation_id
                FROM episodic_memories
                WHERE user_id = $1
                ORDER BY embedding <-> $2
                LIMIT $3
                """,
                user_id, query_embedding, top_k * 3
            )

        memories = []
        for row in rows:
            # Recalculate current weight based on forgetting curve
            memory = EpisodicMemoryEntry(
                id=row["id"],
                user_id=row["user_id"],
                memory_type=row["memory_type"],
                content=row["content"],
                importance=row["importance"],
                current_weight=self._calculate_weight(row),
                created_at=row["created_at"],
                last_accessed=row["last_accessed"],
                access_count=row["access_count"],
                source=row["source"],
                confidence=row["confidence"],
                conversation_id=row["conversation_id"]
            )

            # Filter by minimum weight
            if memory.current_weight >= min_weight:
                memories.append(memory)

        # Sort by hybrid score
        scored = [(m, self._hybrid_score(m, query_embedding, now)) for m in memories]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Update access stats for retrieved memories
        for memory, _ in scored[:top_k]:
            await self._update_access_stats(memory.id)

        return [m for m, _ in scored[:top_k]]

    def _calculate_weight(self, row: dict) -> float:
        """Calculate current weight using Ebbinghaus forgetting curve."""
        now = datetime.utcnow()
        days_since_access = (now - row["last_accessed"]).days
        access_count = row["access_count"]
        base_importance = row["importance"]

        # Memory strength increases with access count
        strength = 1 + (access_count * 0.5)

        # Ebbinghaus: R = e^(-t/S)
        retention = math.exp(-days_since_access / strength)

        return base_importance * retention

    def _hybrid_score(
        self,
        memory: EpisodicMemoryEntry,
        query_embedding: list[float],
        now: datetime
    ) -> float:
        """Calculate hybrid retrieval score."""
        # Semantic similarity (using current_weight as proxy)
        # In production, we'd calculate actual cosine similarity
        semantic_score = memory.current_weight

        # Time freshness (more recent = higher)
        days_old = (now - memory.created_at).days
        time_freshness = 1 / (1 + days_old)

        # Importance
        importance = memory.importance

        # Current weight (after forgetting curve)
        current_weight = memory.current_weight

        # Weighted combination
        return (
            0.4 * semantic_score +
            0.2 * time_freshness +
            0.2 * importance +
            0.2 * current_weight
        )

    async def _find_similar(
        self,
        user_id: str,
        embedding: list[float],
        threshold: float = 0.95
    ) -> EpisodicMemoryEntry | None:
        """Find similar existing memory."""
        async with store.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, user_id, memory_type, content, importance,
                       current_weight, created_at, last_accessed, access_count,
                       source, confidence, conversation_id,
                       1 - (embedding <=> $2) as similarity
                FROM episodic_memories
                WHERE user_id = $1
                AND 1 - (embedding <=> $2) > $3
                ORDER BY embedding <-> $2
                LIMIT 1
                """,
                user_id, embedding, threshold
            )

            if row:
                return EpisodicMemoryEntry(
                    id=row["id"],
                    user_id=row["user_id"],
                    memory_type=row["memory_type"],
                    content=row["content"],
                    importance=row["importance"],
                    current_weight=row["current_weight"],
                    created_at=row["created_at"],
                    last_accessed=row["last_accessed"],
                    access_count=row["access_count"],
                    source=row["source"],
                    confidence=row["confidence"],
                    conversation_id=row["conversation_id"]
                )
            return None

    async def _merge_memory(self, memory_id: uuid.UUID, new_content: str) -> None:
        """Merge new content into existing memory."""
        async with store.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE episodic_memories
                SET content = content || '\n' || $2,
                    access_count = access_count + 1,
                    last_accessed = now(),
                    current_weight = LEAST(current_weight + 0.1, 1.0)
                WHERE id = $1
                """,
                memory_id, new_content
            )

    async def _update_access_stats(self, memory_id: uuid.UUID) -> None:
        """Update access statistics."""
        async with store.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE episodic_memories
                SET access_count = access_count + 1,
                    last_accessed = now()
                WHERE id = $1
                """,
                memory_id
            )

    async def cleanup_forgotten(self, user_id: str, threshold: float = 0.05) -> int:
        """Clean up memories with weight below threshold."""
        async with store.pool.acquire() as conn:
            result = await conn.execute(
                """
                DELETE FROM episodic_memories
                WHERE user_id = $1
                AND current_weight < $2
                AND last_accessed < now() - interval '30 days'
                """,
                user_id, threshold
            )
            return int(result.split()[-1])  # Extract row count


# Global instance
episodic_memory = EpisodicMemoryManager()
