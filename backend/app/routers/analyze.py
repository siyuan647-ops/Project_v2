"""LangGraph-based financial analysis API routes."""

import logging
import time

from fastapi import APIRouter, HTTPException

from app.graph import get_graph
from app.schemas.models import AnalyzeRequest, AnalyzeResponse, InvestmentReport

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    """
    Analyze investment query using LangGraph multi-agent system.

    Flow:
    1. Planner Node: Breaks query into DAG of tasks
    2. Supervisor: Dispatches tasks based on dependencies
    3. Financial/Research Workers: Execute MCP tool calls
    4. Advisor Node: Synthesizes final report
    """
    start_time = time.time()

    try:
        # Get compiled graph
        graph = get_graph()

        # Prepare initial state
        initial_state = {
            "user_query": request.query,
            "tickers": request.tickers or [],
            "plan": None,
            "task_results": {},
            "completed_tasks": [],
            "final_report": None,
            "error_message": None,
        }

        # Execute graph
        logger.info(f"Starting analysis for query: {request.query}")
        result = await graph.ainvoke(initial_state)

        execution_time = time.time() - start_time

        # Check for errors
        if result.get("error_message"):
            return AnalyzeResponse(
                success=False,
                error_message=result["error_message"],
                execution_time_seconds=execution_time,
                tasks_completed=len(result.get("completed_tasks", [])),
                tasks_total=len(result.get("plan", {}).get("tasks", [])),
            )

        # Extract final report
        final_report = result.get("final_report")
        if not final_report:
            return AnalyzeResponse(
                success=False,
                error_message="No report generated",
                execution_time_seconds=execution_time,
                tasks_completed=len(result.get("completed_tasks", [])),
                tasks_total=len(result.get("plan", {}).get("tasks", [])),
            )

        # Handle both dict and InvestmentReport types
        if isinstance(final_report, dict):
            report = InvestmentReport(**final_report)
        else:
            report = final_report

        # Handle plan as Pydantic object or dict
        plan = result.get("plan")
        tasks_total = len(plan.tasks) if plan and hasattr(plan, 'tasks') else 0

        return AnalyzeResponse(
            success=True,
            report=report,
            execution_time_seconds=execution_time,
            tasks_completed=len(result.get("completed_tasks", [])),
            tasks_total=tasks_total,
        )

    except Exception as e:
        logger.exception("Analysis failed")
        execution_time = time.time() - start_time
        return AnalyzeResponse(
            success=False,
            error_message=str(e),
            execution_time_seconds=execution_time,
            tasks_completed=0,
            tasks_total=0,
        )


@router.post("/analyze/stream")
async def analyze_stream(request: AnalyzeRequest):
    """
    Stream analysis progress in real-time.

    Returns SSE events for each completed task.
    """
    from fastapi.responses import StreamingResponse
    import json

    async def event_generator():
        graph = get_graph()

        initial_state = {
            "user_query": request.query,
            "tickers": request.tickers or [],
            "plan": None,
            "task_results": {},
            "completed_tasks": [],
            "final_report": None,
            "error_message": None,
        }

        async for event in graph.astream(initial_state):
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )
