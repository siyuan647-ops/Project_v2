"""Active memory detection - LLM-based important information extraction.

Uses AutoGen agent for memory detection.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage

from app.agents.llm_config import get_model_client
from app.memory.episodic import episodic_memory

logger = logging.getLogger(__name__)

# System prompt for memory detection agent
MEMORY_DETECTION_SYSTEM_PROMPT = """You are a memory detection specialist analyzing user messages.

Your task: Determine if the user's message contains important information that should be saved as long-term memory.

Information Types to Capture:
1. preference - Investment preferences: "I like growth stocks", "I prefer dividend investing"
2. risk_attitude - Risk tolerance: "I can't handle big losses", "I'm comfortable with volatility"
3. sector_preference - Industry preferences: "I'm bullish on AI", "I avoid real estate"
4. decision - Important decisions: "I decided to sell all my positions", "I'm buying 100 shares"
5. background - Key background: "I have 1 million to invest", "I'm retired", "I'm a beginner"
6. taboo - Absolute constraints: "Never buy tobacco stocks", "No crypto under any circumstances"

Output Format (JSON):
- If important: {"is_important": true, "content": "summarized key point", "type": "one of above", "confidence": 0.0-1.0}
- If not important: {"is_important": false}

Rules:
- Summarize the key point concisely (under 50 characters)
- Confidence: 0.9+ for explicit statements, 0.7-0.8 for inferred
- Only mark as important if it affects future investment advice
- "Taboo" type is for absolute prohibitions, not just preferences"""


class ActiveMemoryDetector:
    """Detects important user information for memory storage using AutoGen agent."""

    TYPE_CONFIG = {
        "preference": {"base_importance": 0.8, "decay_days": 90},
        "risk_attitude": {"base_importance": 0.9, "decay_days": 180},
        "sector_preference": {"base_importance": 0.7, "decay_days": 60},
        "decision": {"base_importance": 0.6, "decay_days": 30},
        "background": {"base_importance": 0.75, "decay_days": 365},
        "taboo": {"base_importance": 0.95, "decay_days": 365},
    }

    def __init__(self):
        self._agent: AssistantAgent | None = None

    def _get_agent(self) -> AssistantAgent:
        """Lazy initialization of memory detection agent."""
        if self._agent is None:
            self._agent = AssistantAgent(
                name="MemoryDetector",
                model_client=get_model_client(),
                system_message=MEMORY_DETECTION_SYSTEM_PROMPT,
            )
        return self._agent

    async def detect(
        self,
        user_message: str,
        conversation_context: str | None = None,
    ) -> dict[str, Any] | None:
        """Detect if user message contains important memory-worthy information."""
        if len(user_message.strip()) < 5:
            return None

        try:
            agent = self._get_agent()

            # Build the detection prompt
            prompt = f"Analyze this user message:\n\nUser: {user_message}\n\nOutput (JSON only):"

            response = await agent.on_messages(
                [TextMessage(content=prompt, source="user")],
                cancellation_token=None
            )

            content = response.chat_message.content.strip()

            # Handle markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            if result.get("is_important"):
                memory_type = result.get("type", "preference")
                if memory_type not in self.TYPE_CONFIG:
                    logger.warning(f"[ActiveMemory] Unknown type: {memory_type}, using preference")
                    memory_type = "preference"

                return {
                    "is_important": True,
                    "content": result.get("content", ""),
                    "type": memory_type,
                    "confidence": result.get("confidence", 0.8),
                }

            return None

        except json.JSONDecodeError as e:
            logger.warning(f"[ActiveMemory] JSON parse error: {e}, content: {content[:200]}")
            return None
        except Exception as e:
            logger.error(f"[ActiveMemory] Detection failed: {e}")
            return None

    async def detect_and_store(
        self,
        user_id: str,
        user_message: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Detect important information and store it."""
        detection = await self.detect(user_message)

        if not detection:
            return None

        memory_id = await episodic_memory.write_memory(
            user_id=user_id,
            content=detection["content"],
            memory_type=detection["type"],
            confidence=detection["confidence"],
            source="agent_active",
            conversation_id=conversation_id,
        )

        logger.info(
            f"[ActiveMemory] Stored {detection['type']} for user {user_id}: "
            f"{detection['content'][:50]}..."
        )

        return {
            "memory_id": memory_id,
            "content": detection["content"],
            "type": detection["type"],
            "confidence": detection["confidence"],
        }


class BatchMemoryDetector:
    """Batch detector for processing conversation history."""

    BATCH_SYSTEM_PROMPT = """You are analyzing conversations between a user and an investment advisor.
Extract ALL important information about the user that should be saved as long-term memory.

Information Types:
1. preference - Investment preferences and likes/dislikes
2. risk_attitude - Risk tolerance statements
3. sector_preference - Industry/sector preferences or avoidances
4. decision - Investment decisions made
5. background - Key personal/financial background
6. taboo - Absolute constraints or prohibitions

Output Format (JSON array):
[
  {"content": "summarized point", "type": "type_name", "confidence": 0.0-1.0},
  ...
]

Return empty array [] if no important information found."""

    def __init__(self):
        self._agent: AssistantAgent | None = None

    def _get_agent(self) -> AssistantAgent:
        """Lazy initialization of batch detection agent."""
        if self._agent is None:
            self._agent = AssistantAgent(
                name="BatchMemoryDetector",
                model_client=get_model_client(),
                system_message=self.BATCH_SYSTEM_PROMPT,
            )
        return self._agent

    async def process_conversation(
        self,
        conversation: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Process a conversation to extract all memories."""
        lines = []
        for msg in conversation:
            role = "User" if msg["role"] == "user" else "Advisor"
            lines.append(f"{role}: {msg['content']}")

        conversation_text = "\n".join(lines)

        try:
            agent = self._get_agent()

            prompt = f"Analyze this conversation:\n\n{conversation_text}\n\nOutput (JSON array only):"

            response = await agent.on_messages(
                [TextMessage(content=prompt, source="user")],
                cancellation_token=None
            )

            content = response.chat_message.content.strip()

            # Handle markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            memories = json.loads(content.strip())

            if not isinstance(memories, list):
                logger.warning(f"[BatchMemory] Unexpected format: {memories}")
                return []

            valid_types = set(self.TYPE_CONFIG.keys())
            return [m for m in memories if m.get("type") in valid_types and m.get("content")]

        except Exception as e:
            logger.error(f"[BatchMemory] Processing failed: {e}")
            return []


# Global instances
active_memory_detector = ActiveMemoryDetector()
batch_memory_detector = BatchMemoryDetector()
