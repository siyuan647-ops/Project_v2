"""Memory retrieval with hybrid scoring.

Combines semantic similarity, time freshness, importance, and forgetting curve.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from app.memory.episodic import episodic_memory, EpisodicMemoryEntry
from app.memory.semantic import semantic_memory, SemanticMemoryEntry
from app.memory.short_term import short_term_memory
from app.memory.embeddings import get_embedding_service

logger = logging.getLogger(__name__)


class MemoryRetriever:
    """Unified memory retriever with hybrid scoring."""

    def __init__(
        self,
        semantic_weight: float = 0.4,
        time_weight: float = 0.2,
        importance_weight: float = 0.2,
        forgetting_weight: float = 0.2,
    ):
        self.semantic_weight = semantic_weight
        self.time_weight = time_weight
        self.importance_weight = importance_weight
        self.forgetting_weight = forgetting_weight

    async def retrieve_all(
        self,
        user_id: str,
        query: str,
        conversation_id: str | None = None,
        top_k_episodic: int = 5,
        top_k_semantic: int = 3,
    ) -> dict[str, Any]:
        """Retrieve all relevant memories for a query.

        Returns:
            Dict with:
            - short_term: List of recent messages
            - episodic: List of user-specific memories
            - semantic: List of shared knowledge
            - formatted_context: Combined formatted string for prompt
        """
        # Get query embedding
        emb_service = get_embedding_service()
        query_embedding = await emb_service.encode(query)

        # Retrieve from all memory types in parallel
        short_term_task = short_term_memory.get_messages(
            user_id=user_id,
            conversation_id=conversation_id or "default",
            limit=10   #可改成5条
        )
        episodic_task = episodic_memory.retrieve_relevant(
            user_id=user_id,
            query=query,
            query_embedding=query_embedding,
            top_k=top_k_episodic,
        )
        semantic_task = semantic_memory.search(
            query_embedding=query_embedding,
            top_k=top_k_semantic,
        )

        # Wait for all retrievals
        short_term = await short_term_task
        episodic = await episodic_task
        semantic = await semantic_task

        # Format context
        formatted_context = self._format_context(short_term, episodic, semantic)

        return {
            "short_term": short_term,
            "episodic": episodic,
            "semantic": semantic,
            "formatted_context": formatted_context,
        }

    def _format_context(
        self,
        short_term: list,
        episodic: list[EpisodicMemoryEntry],
        semantic: list[SemanticMemoryEntry],
    ) -> str:
        """Format all memories into a context string for prompts."""
        parts = []

        # Short-term conversation history
        if short_term:
            parts.append("## Recent Conversation")
            for msg in short_term[-6:]:  # Last 6 messages
                role = "User" if msg.role == "user" else "Assistant"
                parts.append(f"[{role}] {msg.content[:150]}")
            parts.append("")

        # User-specific episodic memories
        if episodic:
            parts.append("## What I Know About You")
            for mem in episodic:
                type_labels = {
                    "preference": "偏好",
                    "risk_attitude": "风险偏好",
                    "sector_preference": "行业偏好",
                    "decision": "历史决策",
                    "background": "背景信息",
                    "taboo": "禁忌/回避",
                }
                label = type_labels.get(mem.memory_type, mem.memory_type)
                weight_indicator = "★" if mem.current_weight > 0.5 else ""
                parts.append(f"- [{label}] {mem.content} {weight_indicator}")
            parts.append("")

        # Shared semantic knowledge
        if semantic:
            parts.append("## Relevant Knowledge")
            for mem in semantic:
                parts.append(f"- {mem.content}")
            parts.append("")

        return "\n".join(parts)

    async def retrieve_for_investment_advice(
        self,
        user_id: str,
        query: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Specialized retrieval for investment advisor.

        Prioritizes:
        1. User's risk attitude
        2. Sector preferences and taboos
        3. Past decisions
        4. Relevant financial concepts
        """
        # Get query embedding
        emb_service = get_embedding_service()
        query_embedding = await emb_service.encode(query)

        # Retrieve all memories
        short_term = await short_term_memory.get_messages(
            user_id=user_id,
            conversation_id=conversation_id or "default",
            limit=10
        )

        # Get episodic memories with higher limit for filtering
        episodic = await episodic_memory.retrieve_relevant(
            user_id=user_id,
            query=query,
            query_embedding=query_embedding,
            top_k=10,
            min_weight=0.1,
        )

        # Prioritize critical memory types
        critical_types = {"risk_attitude", "taboo", "preference"}
        critical_memories = [m for m in episodic if m.memory_type in critical_types]
        other_memories = [m for m in episodic if m.memory_type not in critical_types]

        # Re-sort: critical first, then by current_weight
        critical_memories.sort(key=lambda m: m.current_weight, reverse=True)
        other_memories.sort(key=lambda m: m.current_weight, reverse=True)

        prioritized_episodic = critical_memories[:3] + other_memories[:3]

        # Get semantic knowledge - focus on concepts and market facts
        semantic = await semantic_memory.search(
            query_embedding=query_embedding,
            top_k=5,
            min_importance=0.7,
        )

        # Format for investment context
        formatted = self._format_investment_context(
            short_term, prioritized_episodic, semantic
        )

        return {
            "short_term": short_term,
            "episodic": prioritized_episodic,
            "semantic": semantic,
            "formatted_context": formatted,
            "risk_profile": self._extract_risk_profile(critical_memories),
        }

    def _format_investment_context(
        self,
        short_term: list,
        episodic: list[EpisodicMemoryEntry],
        semantic: list[SemanticMemoryEntry],
    ) -> str:
        """Format memories specifically for investment advisor context."""
        parts = []

        parts.append("=" * 50)
        parts.append("USER PROFILE & CONSTRAINTS")
        parts.append("=" * 50)

        # Group episodic by type
        by_type: dict[str, list[EpisodicMemoryEntry]] = {}
        for mem in episodic:
            by_type.setdefault(mem.memory_type, []).append(mem)

        # Risk attitude (most important)
        if "risk_attitude" in by_type:
            parts.append("\n**Risk Attitude:**")
            for mem in by_type["risk_attitude"]:
                parts.append(f"  - {mem.content}")

        # Taboos (must respect)
        if "taboo" in by_type:
            parts.append("\n**Hard Constraints (DO NOT VIOLATE):**")
            for mem in by_type["taboo"]:
                parts.append(f"  ⚠️ {mem.content}")

        # Preferences
        if "preference" in by_type or "sector_preference" in by_type:
            parts.append("\n**Preferences:**")
            for mem in by_type.get("preference", []):
                parts.append(f"  - {mem.content}")
            for mem in by_type.get("sector_preference", []):
                parts.append(f"  - {mem.content}")

        # Past decisions
        if "decision" in by_type:
            parts.append("\n**Recent Decisions:**")
            for mem in by_type["decision"][:2]:
                parts.append(f"  - {mem.content}")

        # Background
        if "background" in by_type:
            parts.append("\n**Background:**")
            for mem in by_type["background"]:
                parts.append(f"  - {mem.content}")

        # Recent conversation
        if short_term:
            parts.append("\n" + "=" * 50)
            parts.append("RECENT CONVERSATION")
            parts.append("=" * 50)
            for msg in short_term[-6:]:
                role = "User" if msg.role == "user" else "Advisor"
                parts.append(f"\n{role}: {msg.content[:200]}")

        # Relevant knowledge
        if semantic:
            parts.append("\n\n" + "=" * 50)
            parts.append("RELEVANT KNOWLEDGE")
            parts.append("=" * 50)
            for mem in semantic[:3]:
                parts.append(f"\n- {mem.content}")

        return "\n".join(parts)

    def _extract_risk_profile(
        self, memories: list[EpisodicMemoryEntry]
    ) -> dict[str, Any]:
        """Extract risk profile from episodic memories."""
        risk_attitudes = [m for m in memories if m.memory_type == "risk_attitude"]

        if not risk_attitudes:
            return {"level": "unknown", "statements": []}

        # Simple keyword-based classification
        conservative_keywords = ["保守", "稳健", "不能承受", "低风险", "保本", "安全"]
        aggressive_keywords = ["激进", "进取", "高风险", "高收益", "能承受", "波动"]

        conservative_score = 0
        aggressive_score = 0

        for mem in risk_attitudes:
            content = mem.content.lower()
            for kw in conservative_keywords:
                if kw in content:
                    conservative_score += 1
            for kw in aggressive_keywords:
                if kw in content:
                    aggressive_score += 1

        if conservative_score > aggressive_score:
            level = "conservative"
        elif aggressive_score > conservative_score:
            level = "aggressive"
        else:
            level = "moderate"

        return {
            "level": level,
            "statements": [m.content for m in risk_attitudes],
        }


# Global instance
memory_retriever = MemoryRetriever()
