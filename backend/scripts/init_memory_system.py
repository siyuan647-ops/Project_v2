#!/usr/bin/env python3
"""Initialize Phase 2 Memory System.

Run this once after database migration to populate semantic memory.
"""

import asyncio
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.storage import store
from app.memory.semantic import semantic_memory
from app.memory.episodic import episodic_memory


async def init_semantic_memory():
    """Initialize semantic memory with financial encyclopedia and policy library."""
    print("Initializing semantic memory...")
    await semantic_memory.initialize()
    print("✓ Semantic memory initialized")


async def verify_memory_system():
    """Verify memory system is working correctly."""
    print("\nVerifying memory system...")

    # Check database connection
    async with store.pool.acquire() as conn:
        # Count tables
        episodic_count = await conn.fetchval("SELECT COUNT(*) FROM episodic_memories")
        semantic_count = await conn.fetchval("SELECT COUNT(*) FROM semantic_memories")

    print(f"  - Episodic memories: {episodic_count}")
    print(f"  - Semantic memories: {semantic_count}")

    if semantic_count >= 30:  # Should have ~30 entries from encyclopedia + policy
        print("✓ Semantic memory populated correctly")
    else:
        print("⚠ Semantic memory may be incomplete")


async def main():
    """Main initialization routine."""
    print("=" * 50)
    print("Phase 2 Memory System Initialization")
    print("=" * 50)

    try:
        # Initialize storage (connects to database)
        print("\n1. Connecting to database...")
        await store.connect()
        print("✓ Database connected")

        # Initialize semantic memory
        print("\n2. Initializing semantic memory...")
        await init_semantic_memory()

        # Verify system
        print("\n3. Verifying system...")
        await verify_memory_system()

        print("\n" + "=" * 50)
        print("Initialization complete!")
        print("=" * 50)

    except Exception as e:
        print(f"\n✗ Initialization failed: {e}")
        raise
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
