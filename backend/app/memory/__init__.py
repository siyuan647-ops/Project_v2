"""Advanced Memory System - Phase 2 Implementation.

分层记忆架构：
- Short-term (Redis): Sliding window of recent N rounds
- Episodic (pgvector): User-specific memories with forgetting curve
- Semantic (pgvector): Shared knowledge base
- Active Memory Detection: LLM-based important information extraction
"""

from app.memory.short_term import ShortTermMemory
from app.memory.episodic import EpisodicMemoryManager
from app.memory.semantic import SemanticMemoryManager
from app.memory.retrieval import MemoryRetriever

# Active memory detector is optional - requires app.core.llm
try:
    from app.memory.active_detection import ActiveMemoryDetector
    __all__ = [
        "ShortTermMemory",
        "EpisodicMemoryManager",
        "SemanticMemoryManager",
        "MemoryRetriever",
        "ActiveMemoryDetector",
    ]
except ImportError:
    __all__ = [
        "ShortTermMemory",
        "EpisodicMemoryManager",
        "SemanticMemoryManager",
        "MemoryRetriever",
    ]
