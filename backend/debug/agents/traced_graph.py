"""LangGraph debug tracing module.

Provides full execution tracing for LangGraph multi-agent system.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from langgraph.graph import StateGraph


@dataclass
class NodeExecutionRecord:
    """Record of a single node execution."""
    node_name: str
    input_state: Dict[str, Any]
    output_state: Dict[str, Any]
    start_time: float
    end_time: float
    error: Optional[str] = None

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "input_keys": list(self.input_state.keys()),
            "output_keys": list(self.output_state.keys()),
            "duration_ms": round(self.duration_ms, 2),
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat(),
            "error": self.error,
        }


@dataclass
class ToolCallRecord:
    """Record of an MCP tool call."""
    tool_name: str
    arguments: Dict[str, Any]
    result: Any
    start_time: float
    end_time: float
    error: Optional[str] = None

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "result_preview": str(self.result)[:200] if self.result else None,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
        }


@dataclass
class GraphExecutionTrace:
    """Complete trace of a graph execution."""
    trace_id: str
    user_query: str
    start_time: float
    end_time: Optional[float] = None
    node_executions: List[NodeExecutionRecord] = field(default_factory=list)
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    final_report: Optional[Dict] = None
    error: Optional[str] = None

    @property
    def total_duration_ms(self) -> float:
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "user_query": self.user_query,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "node_count": len(self.node_executions),
            "tool_call_count": len(self.tool_calls),
            "nodes": [n.to_dict() for n in self.node_executions],
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "final_report": self.final_report,
            "error": self.error,
        }


class GraphTracer:
    """Tracer for LangGraph execution."""

    def __init__(self):
        self._current_trace: Optional[GraphExecutionTrace] = None
        self._all_traces: List[GraphExecutionTrace] = []

    def start_trace(self, trace_id: str, user_query: str) -> GraphExecutionTrace:
        """Start a new execution trace."""
        self._current_trace = GraphExecutionTrace(
            trace_id=trace_id,
            user_query=user_query,
            start_time=time.time(),
        )
        return self._current_trace

    def end_trace(self, error: Optional[str] = None):
        """End the current trace."""
        if self._current_trace:
            self._current_trace.end_time = time.time()
            self._current_trace.error = error
            self._all_traces.append(self._current_trace)

    def record_node_execution(
        self,
        node_name: str,
        input_state: Dict[str, Any],
        output_state: Dict[str, Any],
        start_time: float,
        end_time: float,
        error: Optional[str] = None,
    ):
        """Record a node execution."""
        if self._current_trace:
            record = NodeExecutionRecord(
                node_name=node_name,
                input_state=self._sanitize_state(input_state),
                output_state=self._sanitize_state(output_state),
                start_time=start_time,
                end_time=end_time,
                error=error,
            )
            self._current_trace.node_executions.append(record)

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        start_time: float,
        end_time: float,
        error: Optional[str] = None,
    ):
        """Record an MCP tool call."""
        if self._current_trace:
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                start_time=start_time,
                end_time=end_time,
                error=error,
            )
            self._current_trace.tool_calls.append(record)

    def set_final_report(self, report: Dict):
        """Set the final report."""
        if self._current_trace:
            self._current_trace.final_report = report

    def get_current_trace(self) -> Optional[GraphExecutionTrace]:
        """Get the current trace."""
        return self._current_trace

    def get_last_trace(self) -> Optional[Dict[str, Any]]:
        """Get the most recent trace as dict."""
        if not self._all_traces:
            return None
        return self._all_traces[-1].to_dict()

    def get_all_traces(self) -> List[Dict[str, Any]]:
        """Get all traces."""
        return [t.to_dict() for t in self._all_traces]

    def clear_traces(self):
        """Clear all traces."""
        self._all_traces.clear()

    def _sanitize_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize state for logging (remove large data)."""
        sanitized = {}
        for key, value in state.items():
            if key == "task_results" and isinstance(value, dict):
                sanitized[key] = {k: f"<TaskResult: {k}>" for k in value.keys()}
            elif key == "final_report" and value:
                sanitized[key] = "<InvestmentReport>"
            elif key == "plan" and value:
                sanitized[key] = "<Plan>"
            else:
                sanitized[key] = value
        return sanitized


# Global tracer instance
tracer = GraphTracer()
