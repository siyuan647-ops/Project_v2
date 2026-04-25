"""LangSmith tracing integration for the financial agent system.

Uses LangSmith's REST API directly (no LangChain dependency) to trace:
- Routing decisions
- Agent execution
- Tool calls
- End-to-end conversations

Free tier limits:
- 5,000 traces/month
- 30-day data retention
- Perfect for development and small production workloads
"""

from __future__ import annotations

import asyncio
import os
import uuid
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Optional

import httpx

from app.context import get_conversation_id

# Configuration
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "financial-agent")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Context for nested tracing
_current_run_id: ContextVar[Optional[str]] = ContextVar("langsmith_run_id", default=None)
_current_trace_id: ContextVar[Optional[str]] = ContextVar("langsmith_trace_id", default=None)


class LangSmithTracer:
    """Lightweight LangSmith tracer for non-LangChain applications.

    Tracks runs with parent-child relationships for full pipeline visibility.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or LANGSMITH_API_KEY
        self.project = LANGSMITH_PROJECT
        self.base_url = LANGSMITH_ENDPOINT
        self.headers = {"x-api-key": self.api_key} if self.api_key else {}
        self._enabled = bool(self.api_key)

    def is_enabled(self) -> bool:
        return self._enabled

    async def start_trace(
        self,
        name: str,
        inputs: dict[str, Any],
        run_type: str = "chain",
        tags: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Start a new trace (top-level run).

        Args:
            name: Name of the trace (e.g., "followup_pipeline")
            inputs: Input parameters
            run_type: Type of run - "chain", "llm", "tool", "retriever"
            tags: Optional tags for filtering

        Returns:
            Run ID if tracing is enabled, None otherwise
        """
        if not self._enabled:
            return None

        run_id = str(uuid.uuid4())
        trace_id = str(uuid.uuid4())

        # Get conversation ID from context if available
        conv_id = get_conversation_id()

        data = {
            "id": run_id,
            "trace_id": trace_id,
            "name": name,
            "run_type": run_type,
            "inputs": inputs,
            "start_time": datetime.utcnow().isoformat() + "Z",
            "project_name": self.project,
            "tags": tags or [],
            "extra": {
                "conversation_id": conv_id,
            }
        }

        # Fire and forget - don't block the request
        asyncio.create_task(self._post_run(data))

        # Set context for child runs
        _current_trace_id.set(trace_id)
        _current_run_id.set(run_id)

        return run_id

    async def start_child_run(
        self,
        name: str,
        inputs: dict[str, Any],
        run_type: str = "chain",
        tags: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Start a child run within the current trace.

        Args:
            name: Name of the run (e.g., "enhanced_router", "get_stock_info")
            inputs: Input parameters
            run_type: Type of run
            tags: Optional tags

        Returns:
            Run ID if tracing is enabled, None otherwise
        """
        if not self._enabled:
            return None

        parent_run_id = _current_run_id.get()
        trace_id = _current_trace_id.get()

        run_id = str(uuid.uuid4())

        data = {
            "id": run_id,
            "trace_id": trace_id,
            "parent_run_id": parent_run_id,
            "name": name,
            "run_type": run_type,
            "inputs": inputs,
            "start_time": datetime.utcnow().isoformat() + "Z",
            "project_name": self.project,
            "tags": tags or [],
        }

        asyncio.create_task(self._post_run(data))

        # Update context to this run (for nested children)
        token = _current_run_id.set(run_id)

        return run_id, token

    async def end_trace(
        self,
        run_id: Optional[str],
        outputs: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """End a trace with outputs or error.

        Args:
            run_id: The run ID to end
            outputs: Output data (truncated if large)
            error: Error message if failed
        """
        if not self._enabled or not run_id:
            return

        # Truncate large outputs
        if outputs:
            outputs = self._truncate_outputs(outputs)

        data = {
            "id": run_id,
            "outputs": outputs,
            "error": error,
            "end_time": datetime.utcnow().isoformat() + "Z",
            "status": "error" if error else "success",
        }

        asyncio.create_task(self._patch_run(run_id, data))

        # Clear context
        _current_run_id.set(None)
        _current_trace_id.set(None)

    async def end_child_run(
        self,
        run_id: Optional[str],
        outputs: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
        token: Optional[Any] = None,
    ) -> None:
        """End a child run and restore parent context."""
        if not self._enabled or not run_id:
            return

        if outputs:
            outputs = self._truncate_outputs(outputs)

        data = {
            "id": run_id,
            "outputs": outputs,
            "error": error,
            "end_time": datetime.utcnow().isoformat() + "Z",
            "status": "error" if error else "success",
        }

        asyncio.create_task(self._patch_run(run_id, data))

        # Restore parent context
        if token:
            _current_run_id.reset(token)

    async def log_feedback(
        self,
        run_id: str,
        key: str,
        score: Optional[float] = None,
        comment: Optional[str] = None,
    ) -> None:
        """Log feedback for a run (human evaluation).

        Args:
            run_id: The run to attach feedback to
            key: Feedback type (e.g., "user_rating", "accuracy")
            score: Numeric score (0-1 or 1-5)
            comment: Text comment
        """
        if not self._enabled:
            return

        data = {
            "run_id": run_id,
            "key": key,
            "score": score,
            "comment": comment,
        }

        url = f"{self.base_url}/feedback"
        asyncio.create_task(self._post(url, data))

    def _truncate_outputs(self, outputs: dict, max_length: int = 1000) -> dict:
        """Truncate large outputs to stay within limits."""
        truncated = {}
        for key, value in outputs.items():
            if isinstance(value, str) and len(value) > max_length:
                truncated[key] = value[:max_length] + "... [truncated]"
            else:
                truncated[key] = value
        return truncated

    async def _post_run(self, data: dict) -> None:
        """POST a new run to LangSmith."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(
                    f"{self.base_url}/runs",
                    json=data,
                    headers=self.headers,
                )
                response.raise_for_status()
        except Exception as e:
            # Silent fail - don't break the app if LangSmith is down
            print(f"[LangSmith] Failed to post run: {e}")

    async def _patch_run(self, run_id: str, data: dict) -> None:
        """PATCH a run to update it."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.patch(
                    f"{self.base_url}/runs/{run_id}",
                    json=data,
                    headers=self.headers,
                )
                response.raise_for_status()
        except Exception as e:
            print(f"[LangSmith] Failed to patch run: {e}")

    async def _post(self, url: str, data: dict) -> None:
        """Generic POST request."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(
                    url,
                    json=data,
                    headers=self.headers,
                )
                response.raise_for_status()
        except Exception as e:
            print(f"[LangSmith] Failed to post: {e}")


# Global tracer instance
tracer = LangSmithTracer()


# Convenience context manager for tracing
class TraceContext:
    """Async context manager for tracing a block of code.

    Usage:
        async with TraceContext("my_operation", inputs={"key": "value"}) as run_id:
            result = await do_something()
            # Automatically ends trace when exiting context
    """

    def __init__(
        self,
        name: str,
        inputs: dict[str, Any],
        run_type: str = "chain",
        tags: Optional[list[str]] = None,
        is_child: bool = False,
    ):
        self.name = name
        self.inputs = inputs
        self.run_type = run_type
        self.tags = tags
        self.is_child = is_child
        self.run_id: Optional[str] = None
        self.token: Optional[Any] = None

    async def __aenter__(self) -> Optional[str]:
        if self.is_child:
            self.run_id, self.token = await tracer.start_child_run(
                name=self.name,
                inputs=self.inputs,
                run_type=self.run_type,
                tags=self.tags,
            )
        else:
            self.run_id = await tracer.start_trace(
                name=self.name,
                inputs=self.inputs,
                run_type=self.run_type,
                tags=self.tags,
            )
        return self.run_id

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        error = str(exc_val) if exc_val else None

        if self.is_child:
            await tracer.end_child_run(
                run_id=self.run_id,
                error=error,
                token=self.token,
            )
        else:
            await tracer.end_trace(
                run_id=self.run_id,
                error=error,
            )
