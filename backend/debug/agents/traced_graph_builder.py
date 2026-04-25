"""Traced LangGraph builder with full execution tracing."""

from __future__ import annotations

import operator
import uuid
from typing import Annotated, Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.schemas.models import InvestmentReport, Plan
from debug.agents.traced_graph import tracer
from debug.agents.traced_nodes import (
    traced_advisor_node,
    traced_financial_worker_node,
    traced_planner_node,
    traced_research_worker_node,
    traced_supervisor_node,
)


class TracedAgentState(TypedDict):
    """State schema for traced financial analysis graph."""
    user_query: str
    tickers: List[str]
    plan: Plan | None
    task_results: Annotated[Dict[str, Any], operator.ior]
    completed_tasks: Annotated[List[str], operator.iadd]
    final_report: InvestmentReport | None
    error_message: str | None
    trace_id: str


def create_traced_graph():
    """Create traced version of the financial analysis graph."""
    builder = StateGraph(TracedAgentState)

    # Add traced nodes
    builder.add_node("planner", traced_planner_node)
    builder.add_node("supervisor", traced_supervisor_node)
    builder.add_node("financial_worker", traced_financial_worker_node)
    builder.add_node("research_worker", traced_research_worker_node)
    builder.add_node("advisor", traced_advisor_node)

    # Define edges
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges("supervisor", traced_supervisor_node)
    builder.add_edge("financial_worker", "supervisor")
    builder.add_edge("research_worker", "supervisor")
    builder.add_edge("advisor", END)

    return builder.compile()


# Global traced graph instance
_traced_graph_instance = None


def get_traced_graph():
    """Get or create the traced graph instance."""
    global _traced_graph_instance
    if _traced_graph_instance is None:
        _traced_graph_instance = create_traced_graph()
    return _traced_graph_instance


async def run_traced_analysis(query: str, tickers: List[str] = None) -> Dict[str, Any]:
    """Run analysis with full tracing.

    Args:
        query: User's investment research question
        tickers: Optional list of tickers

    Returns:
        Dict containing result and trace information
    """
    import time

    trace_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    # Start trace
    tracer.start_trace(trace_id, query)

    try:
        graph = get_traced_graph()

        initial_state = {
            "user_query": query,
            "tickers": tickers or [],
            "plan": None,
            "task_results": {},
            "completed_tasks": [],
            "final_report": None,
            "error_message": None,
            "trace_id": trace_id,
        }

        result = await graph.ainvoke(initial_state)

        execution_time = time.time() - start_time

        # End trace
        tracer.end_trace(error=result.get("error_message"))

        # Get trace data
        trace_data = tracer.get_last_trace()

        return {
            "success": result.get("error_message") is None,
            "trace_id": trace_id,
            "execution_time_seconds": execution_time,
            "result": result,
            "trace": trace_data,
        }

    except Exception as e:
        tracer.end_trace(error=str(e))
        trace_data = tracer.get_last_trace()

        return {
            "success": False,
            "trace_id": trace_id,
            "execution_time_seconds": time.time() - start_time,
            "error": str(e),
            "trace": trace_data,
        }
