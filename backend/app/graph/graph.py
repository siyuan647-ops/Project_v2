"""LangGraph StateGraph definition for Multi-Agent Financial System.

This module defines the graph structure and compilation.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.graph.nodes import (
    advisor_node,
    financial_worker_node,
    planner_node,
    research_worker_node,
)
from app.schemas.models import InvestmentReport, Plan, Task


class AgentState(TypedDict):
    """State schema for the financial analysis graph.

    Uses Annotated types with operators for proper state merging
    when parallel tasks update the same keys.
    """
    user_query: str
    tickers: List[str]
    plan: Plan | None
    task_results: Annotated[Dict[str, Any], operator.ior]
    completed_tasks: Annotated[List[str], operator.iadd]
    final_report: InvestmentReport | None
    error_message: str | None


def dispatch_tasks(state: AgentState) -> List[Send]:
    """Conditional edge: Dispatch ready tasks to workers.

    This function returns Send commands for tasks whose dependencies are satisfied.
    """
    plan: Plan | None = state.get("plan")
    if plan is None or not plan.tasks:
        return [Send("advisor", {"task": Task(
            task_id="advisor_1",
            agent_role="advisor",
            instruction="Generate report",
            depends_on=[]
        )})]

    completed_tasks: List[str] = state.get("completed_tasks", [])
    task_results: Dict[str, Any] = state.get("task_results", {})

    sends = []

    for task in plan.tasks:
        # Skip already completed or dispatched tasks
        if task.task_id in completed_tasks or task.task_id in task_results:
            continue

        # Check if all dependencies are satisfied
        deps_satisfied = all(
            dep_id in completed_tasks for dep_id in task.depends_on
        )

        if deps_satisfied:
            # Dispatch to appropriate worker
            if task.agent_role == "financial":
                sends.append(Send("financial_worker", {"task": task}))
            elif task.agent_role == "research":
                sends.append(Send("research_worker", {"task": task}))
            elif task.agent_role == "advisor":
                sends.append(Send("advisor", {"task": task}))

    # If no tasks ready but not all complete, we have a problem
    if not sends:
        # Check if all tasks are done
        all_task_ids = {t.task_id for t in plan.tasks}
        if all_task_ids.issubset(set(completed_tasks)):
            # All done, go to end
            return [Send("advisor", {"task": Task(
                task_id="advisor_final",
                agent_role="advisor",
                instruction="Generate final report",
                depends_on=[]
            )})]

    return sends


def route_after_worker(state: AgentState) -> str:
    """After worker completes, route back to dispatch."""
    return "dispatch"


def create_financial_analysis_graph():
    """Create and configure the financial analysis StateGraph.

    Graph structure:
        START -> planner -> dispatch
        dispatch -> [financial_worker | research_worker | advisor] (dynamic)
        [financial_worker | research_worker] -> dispatch (loop back)
        advisor -> END

    Returns:
        Compiled StateGraph ready for invocation
    """
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("planner", planner_node)
    builder.add_node("dispatch", lambda state: state)  # No-op node, dispatch is done by conditional edge
    builder.add_node("financial_worker", financial_worker_node)
    builder.add_node("research_worker", research_worker_node)
    builder.add_node("advisor", advisor_node)

    # Define edges
    # Start -> Planner
    builder.add_edge(START, "planner")

    # Planner -> Dispatch
    builder.add_edge("planner", "dispatch")

    # Dispatch -> Workers (conditional, dynamic dispatch)
    builder.add_conditional_edges("dispatch", dispatch_tasks)

    # Workers -> Dispatch (loop back for more tasks)
    builder.add_edge("financial_worker", "dispatch")
    builder.add_edge("research_worker", "dispatch")

    # Advisor -> END
    builder.add_edge("advisor", END)

    return builder.compile()


# Global graph instance (lazy initialization)
_graph_instance = None


def get_graph():
    """Get or create the compiled graph instance."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = create_financial_analysis_graph()
    return _graph_instance
