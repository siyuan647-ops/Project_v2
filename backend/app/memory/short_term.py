"""Short-term memory management using Redis.

Sliding window of recent N rounds of conversation.
TTL: 24 hours
Max items: 10 rounds
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

# Try to import redis, fallback to in-memory if not available
try:
    import redis.asyncio as redis
    _has_redis = True
except ImportError:
    _has_redis = False
    redis = None

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A message in the conversation."""
    role: str  # 'user', 'assistant', 'system'
    content: str
    timestamp: str
    metadata: dict[str, Any] | None = None


class ShortTermMemory:
    """Redis-based short-term memory with sliding window."""

    def __init__(self, max_rounds: int = 10, ttl_hours: int = 24):
        self.max_rounds = max_rounds
        self.ttl = ttl_hours * 3600  # seconds
        self._redis: Any | None = None

    async def _get_redis(self) -> Any | None:
        """Lazy initialization of Redis connection."""
        if self._redis is None and _has_redis and redis is not None:
            # Try to connect to Redis
            try:
                self._redis = redis.Redis(
                    host='localhost',
                    port=6379,
                    db=0,
                    decode_responses=True
                )
                await self._redis.ping()
            except Exception as e:
                logger.warning(f"Redis not available, using in-memory fallback: {e}")
                # Fallback: use in-memory storage (will be lost on restart)
                self._redis = None
                return None
        return self._redis

    def _key(self, user_id: str, conversation_id: str) -> str:
        """Generate Redis key."""
        return f"short_term:{user_id}:{conversation_id}"

    async def add_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None
    ) -> None:
        """Add a message to short-term memory."""
        redis_conn = await self._get_redis()

        message = Message(
            role=role,
            content=content,
            timestamp=datetime.now().isoformat(),
            metadata=metadata
        )

        key = self._key(user_id, conversation_id)

        if redis_conn:
            # Use Redis list with LPUSH (newest first)
            await redis_conn.lpush(key, json.dumps(message.__dict__))
            # Trim to max_rounds * 2 (each round has user + assistant)
            await redis_conn.ltrim(key, 0, self.max_rounds * 2 - 1)
            # Set TTL
            await redis_conn.expire(key, self.ttl)
        else:
            # In-memory fallback (not persisted)
            if not hasattr(self, '_memory'):
                self._memory = {}
            if key not in self._memory:
                self._memory[key] = []
            self._memory[key].insert(0, message.__dict__)
            self._memory[key] = self._memory[key][:self.max_rounds * 2]

    async def get_messages(
        self,
        user_id: str,
        conversation_id: str,
        limit: int | None = None
    ) -> list[Message]:
        """Get recent messages from short-term memory."""
        redis_conn = await self._get_redis()
        key = self._key(user_id, conversation_id)

        limit = limit or self.max_rounds * 2

        if redis_conn:
            data = await redis_conn.lrange(key, 0, limit - 1)
            messages = [Message(**json.loads(d)) for d in data]
        else:
            # In-memory fallback
            if not hasattr(self, '_memory'):
                return []
            data = self._memory.get(key, [])
            messages = [Message(**d) for d in data[:limit]]

        # Return in chronological order (oldest first)
        return list(reversed(messages))

    async def clear(self, user_id: str, conversation_id: str) -> None:
        """Clear short-term memory for a conversation."""
        redis_conn = await self._get_redis()
        key = self._key(user_id, conversation_id)

        if redis_conn:
            await redis_conn.delete(key)
        elif hasattr(self, '_memory'):
            self._memory.pop(key, None)

    async def get_conversation_summary(
        self,
        user_id: str,
        conversation_id: str
    ) -> str:
        """Get a text summary of the conversation for context building."""
        messages = await self.get_messages(user_id, conversation_id)

        if not messages:
            return ""

        lines = []
        for msg in messages:
            role_name = "用户" if msg.role == "user" else "助手"
            lines.append(f"[{role_name}] {msg.content[:200]}")

        return "\n".join(lines)


from datetime import datetime  # noqa: E402


# Global instance
short_term_memory = ShortTermMemory()
