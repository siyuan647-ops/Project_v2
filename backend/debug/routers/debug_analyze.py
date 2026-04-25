"""Debug router for LangGraph analysis with full tracing."""

import json
import time
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.schemas.models import InvestmentReport
from debug.agents.traced_graph import tracer
from debug.agents.traced_graph_builder import run_traced_analysis

router = APIRouter(prefix="/debug/analyze", tags=["debug"])


class DebugAnalyzeRequest(BaseModel):
    """Request for debug analysis."""
    query: str
    tickers: List[str] = []


class DebugAnalyzeResponse(BaseModel):
    """Response with full trace information."""
    success: bool
    trace_id: str
    execution_time_seconds: float
    report: InvestmentReport | None = None
    error: str | None = None
    trace: Dict[str, Any] | None = None


@router.post("/trace", response_model=DebugAnalyzeResponse)
async def analyze_with_trace(request: DebugAnalyzeRequest):
    """
    Run analysis with full execution tracing.

    Returns detailed trace of:
    - Node executions (planner, supervisor, workers, advisor)
    - MCP tool calls
    - LLM calls (planning, structuring)
    - Timing information
    """
    result = await run_traced_analysis(request.query, request.tickers)

    return DebugAnalyzeResponse(
        success=result["success"],
        trace_id=result["trace_id"],
        execution_time_seconds=result["execution_time_seconds"],
        report=result["result"].get("final_report") if result["success"] else None,
        error=result.get("error"),
        trace=result.get("trace"),
    )


@router.post("/trace/stream")
async def analyze_with_trace_stream(request: DebugAnalyzeRequest):
    """
    Stream analysis with real-time trace events.

    Returns SSE events for each completed step.
    """
    from fastapi.responses import StreamingResponse

    async def event_generator():
        import asyncio

        trace_id = request.query[:20] + "..."
        start_time = time.time()

        # Send initial event
        yield f"data: {json.dumps({'type': 'start', 'trace_id': trace_id, 'query': request.query}, default=str)}\n\n"

        # Run traced analysis
        result = await run_traced_analysis(request.query, request.tickers)

        # Send trace events
        trace = result.get("trace", {})
        for node in trace.get("nodes", []):
            yield f"data: {json.dumps({'type': 'node_complete', 'data': node}, default=str)}\n\n"
            await asyncio.sleep(0.1)  # Small delay for streaming effect

        for tool_call in trace.get("tool_calls", []):
            yield f"data: {json.dumps({'type': 'tool_call', 'data': tool_call}, default=str)}\n\n"
            await asyncio.sleep(0.1)

        # Send final result
        yield f"data: {json.dumps({
            'type': 'complete',
            'success': result['success'],
            'execution_time': result['execution_time_seconds'],
            'report_title': result.get('result', {}).get('final_report', {}).get('report_title') if result['success'] else None
        }, default=str)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )


@router.get("/traces")
async def get_all_traces():
    """Get all execution traces from current session."""
    return {
        "traces": tracer.get_all_traces()
    }


@router.get("/traces/latest")
async def get_latest_trace():
    """Get the most recent execution trace."""
    trace = tracer.get_last_trace()
    if not trace:
        raise HTTPException(status_code=404, detail="No traces found")
    return trace


@router.get("/traces/{trace_id}")
async def get_trace_by_id(trace_id: str):
    """Get a specific trace by ID."""
    # Search in all traces
    for trace in tracer._all_traces:
        if trace.trace_id == trace_id:
            return trace.to_dict()
    raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")


@router.delete("/traces")
async def clear_traces():
    """Clear all traces."""
    tracer.clear_traces()
    return {"message": "All traces cleared"}


@router.post("/test/mcp")
async def test_mcp_connection():
    """Test MCP server connection."""
    from app.mcp_client import get_mcp_client

    try:
        client = get_mcp_client()
        tools = await client.list_tools()
        return {
            "success": True,
            "tools_count": len(tools),
            "tools": [t["name"] for t in tools]
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
