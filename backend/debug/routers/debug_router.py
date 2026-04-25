"""Debug API router with full execution tracing."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from debug.agents.traced_orchestrator import traced_orchestrate

router = APIRouter()


class DebugRequest(BaseModel):
    """Debug request."""
    question: str
    include_traces: bool = True


class DebugResponse(BaseModel):
    """Debug response with full execution traces."""
    answer: str
    routing: dict
    execution_flow: list
    agent_traces: list
    token_summary: dict
    execution_time_ms: float


@router.post("/trace", response_model=DebugResponse)
async def debug_trace(req: DebugRequest):
    """
    Execute with full tracing and return complete execution details.

    Returns:
        - Final answer
        - Routing decision
        - Step-by-step execution flow
        - Each agent's input/output with token estimates
        - Total execution time
    """
    try:
        result = await traced_orchestrate(user_question=req.question)

        # Calculate token summary
        total_tokens = 0
        token_breakdown = []

        for trace in result.agent_traces:
            tokens = trace.get("tokens", {})
            total = tokens.get("total_tokens", 0)
            total_tokens += total
            token_breakdown.append({
                "agent": trace.get("agent_name"),
                "input": tokens.get("input_tokens", 0),
                "output": tokens.get("output_tokens", 0),
                "total": total
            })

        return DebugResponse(
            answer=result.answer,
            routing={
                "intent": result.planner_output.intent,
                "mode": result.planner_output.routing_mode.value,
                "target_agents": result.planner_output.target_agents,
                "entities": result.planner_output.extracted_entities,
            },
            execution_flow=result.execution_flow,
            agent_traces=result.agent_traces if req.include_traces else [],
            token_summary={
                "total_estimated_tokens": total_tokens,
                "breakdown": token_breakdown,
                "by_agent": {t["agent"]: t["total"] for t in token_breakdown}
            },
            execution_time_ms=result.execution_time_ms
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/quick")
async def debug_quick(req: DebugRequest):
    """Quick debug - returns answer and basic info only."""
    result = await traced_orchestrate(user_question=req.question)

    return {
        "answer": result.answer,
        "mode": result.planner_output.routing_mode.value,
        "agents_involved": [t.get("agent_name") for t in result.agent_traces],
        "total_tokens": sum(t.get("tokens", {}).get("total_tokens", 0) for t in result.agent_traces),
        "time_ms": result.execution_time_ms
    }
