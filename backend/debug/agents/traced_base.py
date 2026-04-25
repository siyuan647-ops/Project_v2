"""Base class for traced agents with full debugging capabilities."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import ChatMessage, TextMessage
from autogen_core.models import CreateResult


@dataclass
class AgentTrace:
    """Complete trace of an agent execution."""
    agent_name: str
    input_messages: list[dict] = field(default_factory=list)
    system_message: str = ""
    output_content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    timing: dict = field(default_factory=dict)
    token_estimate: dict = field(default_factory=dict)


class TracedAgentMixin:
    """Mixin to add tracing capabilities to any agent."""

    _current_trace: AgentTrace | None = None
    _all_traces: list[AgentTrace] = []

    def _start_trace(self, name: str, messages: list[ChatMessage]):
        """Start a new execution trace."""
        self._current_trace = AgentTrace(
            agent_name=name,
            input_messages=[
                {"role": "user", "content": msg.content, "source": getattr(msg, 'source', 'user')}
                for msg in messages
            ],
            timing={"start": time.time()}
        )

    def _end_trace(self, result: Any):
        """End the current trace with result."""
        if self._current_trace:
            self._current_trace.timing["end"] = time.time()
            self._current_trace.timing["duration_ms"] = (
                self._current_trace.timing["end"] - self._current_trace.timing["start"]
            ) * 1000

            # Capture output
            if hasattr(result, 'chat_message'):
                self._current_trace.output_content = result.chat_message.content
            elif hasattr(result, 'content'):
                self._current_trace.output_content = result.content

            # Estimate tokens
            input_text = "\n".join(str(m.get("content", "")) for m in self._current_trace.input_messages)
            self._current_trace.token_estimate = {
                "input_tokens": len(input_text) // 4,
                "output_tokens": len(self._current_trace.output_content) // 4,
                "total_tokens": (len(input_text) + len(self._current_trace.output_content)) // 4
            }

            self._all_traces.append(self._current_trace)

    def get_last_trace(self) -> dict | None:
        """Get the most recent trace as dict."""
        if not self._all_traces:
            return None
        trace = self._all_traces[-1]
        return {
            "agent_name": trace.agent_name,
            "input": trace.input_messages,
            "output": {
                "content": trace.output_content,
                "length": len(trace.output_content)
            },
            "timing": {
                "duration_ms": round(trace.timing.get("duration_ms", 0), 2)
            },
            "tokens": trace.token_estimate,
            "tool_calls": trace.tool_calls
        }

    def get_all_traces(self) -> list[AgentTrace]:
        """Get all traces."""
        return self._all_traces.copy()

    def clear_traces(self):
        """Clear all traces."""
        self._all_traces.clear()

    def to_dict(self) -> dict:
        """Convert trace to dictionary for serialization."""
        trace = self._current_trace
        if not trace:
            return {}

        return {
            "agent_name": trace.agent_name,
            "input": trace.input_messages,
            "output": {
                "content": trace.output_content,
                "length": len(trace.output_content)
            },
            "timing": {
                "duration_ms": round(trace.timing.get("duration_ms", 0), 2)
            },
            "tokens": trace.token_estimate,
            "tool_calls": trace.tool_calls
        }


class TracedAssistantAgent(TracedAgentMixin, AssistantAgent):
    """AssistantAgent with full tracing capabilities."""

    async def on_messages(
        self,
        messages: list[ChatMessage],
        cancellation_token: Any | None = None,
    ) -> Any:
        """Override to capture full interaction."""
        self._start_trace(self.name, messages)

        result = await super().on_messages(messages, cancellation_token)

        self._end_trace(result)

        return result

    async def on_messages_stream(
        self,
        messages: list[ChatMessage],
        cancellation_token: Any | None = None,
    ) -> AsyncGenerator[Any, None]:
        """Stream version with tracing."""
        self._start_trace(self.name, messages)

        final_result = None
        async for message in super().on_messages_stream(messages, cancellation_token):
            final_result = message
            yield message

        self._end_trace(final_result)
