"""Traced LangGraph Nodes with full execution logging.

This module wraps the production nodes with tracing capabilities.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langgraph.types import Send

from app.config import settings
from app.graph.nodes import (
    ADVISOR_PROMPT,
    FINANCIAL_TOOLS_DESCRIPTION,
    RESEARCH_TOOLS_DESCRIPTION,
    financial_structuring_llm,
    llm,
    sentiment_structuring_llm,
    advisor_structuring_llm,
)
from app.mcp_client import get_mcp_client
from app.schemas.models import (
    AdvisorContextPacket,
    FinancialMetrics,
    InvestmentReport,
    NewsSentiment,
    Plan,
    Task,
)
from debug.agents.traced_graph import tracer


# =============================================================================
# Traced Planner Node
# =============================================================================

PLANNER_SYSTEM_PROMPT = """You are a financial research planner. Your job is to break down user queries into a DAG of tasks.

## Task Types
- `financial`: Get financial metrics, stock prices, fundamentals
- `research`: Get news, sentiment, industry trends
- `advisor`: Synthesize final investment report (always last)

## Rules
1. Each task must have a unique task_id: "financial_1", "research_1", etc.
2. Use `depends_on` to create dependencies. A task can only start when all its dependencies complete.
3. Financial and Research tasks can be PARALLEL if they don't depend on each other.
4. Advisor task must depend on ALL data collection tasks.
5. Instruction must be specific: include ticker, metrics needed, time range.
"""


async def traced_planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Traced version of planner node."""
    from langchain_core.messages import HumanMessage, SystemMessage

    start_time = time.time()
    node_name = "planner"
    error = None
    output_state = {}

    try:
        user_query = state["user_query"]

        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=f"Create a task plan for: {user_query}")
        ]

        planning_llm = llm.with_structured_output(Plan)
        plan = await planning_llm.ainvoke(messages)

        output_state = {"plan": plan}

        # Record tool call for planning
        tracer.record_tool_call(
            tool_name="llm_planning",
            arguments={"query": user_query},
            result={"tasks_count": len(plan.tasks), "reasoning": plan.reasoning[:200]},
            start_time=start_time,
            end_time=time.time(),
        )

        return output_state

    except Exception as e:
        error = str(e)
        raise
    finally:
        tracer.record_node_execution(
            node_name=node_name,
            input_state=state,
            output_state=output_state,
            start_time=start_time,
            end_time=time.time(),
            error=error,
        )


# =============================================================================
# Traced Supervisor Node
# =============================================================================

async def traced_supervisor_node(state: Dict[str, Any]) -> List[Send]:
    """Traced version of supervisor node with detailed dispatch logging."""
    start_time = time.time()
    node_name = "supervisor"
    error = None

    plan: Plan = state["plan"]
    completed_tasks: List[str] = state.get("completed_tasks", [])
    task_results: Dict[str, Any] = state.get("task_results", {})

    sends = []
    dispatch_log = []

    for task in plan.tasks:
        if task.task_id in completed_tasks or task.task_id in task_results:
            continue

        deps_satisfied = all(
            dep_id in completed_tasks for dep_id in task.depends_on
        )

        if deps_satisfied:
            node_map = {
                "financial": "financial_worker",
                "research": "research_worker",
                "advisor": "advisor",
            }
            target_node = node_map.get(task.agent_role)
            if target_node:
                sends.append(Send(target_node, {"task": task}))
                dispatch_log.append({
                    "task_id": task.task_id,
                    "agent_role": task.agent_role,
                    "target_node": target_node,
                    "instruction_preview": task.instruction[:100],
                })

    # Record dispatch decision
    tracer.record_tool_call(
        tool_name="supervisor_dispatch",
        arguments={
            "completed_tasks": completed_tasks,
            "pending_tasks": [t.task_id for t in plan.tasks if t.task_id not in completed_tasks],
        },
        result={
            "dispatched": dispatch_log,
            "dispatch_count": len(sends),
        },
        start_time=start_time,
        end_time=time.time(),
    )

    tracer.record_node_execution(
        node_name=node_name,
        input_state=state,
        output_state={"dispatched_tasks": [s.args["task"].task_id for s in sends]},
        start_time=start_time,
        end_time=time.time(),
        error=error,
    )

    return sends


# =============================================================================
# Traced Financial Worker Node
# =============================================================================

FINANCIAL_WORKER_PROMPT = f"""You are a Financial Data Analyst. Your job is to:
1. Call MCP tools to fetch raw financial data
2. Structure the raw data into FinancialMetrics format
3. Return ONLY the structured JSON

{FINANCIAL_TOOLS_DESCRIPTION}

## Output Format
You must return a valid FinancialMetrics object with these fields:
- ticker: string
- current_price: float or null
- market_cap: float or null
- pe_ratio: float or null
- pb_ratio: float or null
- revenue_growth: float or null
- profit_margin: float or null
- debt_to_equity: float or null
- financial_health_score: int (0-100) or null
"""


async def traced_financial_worker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Traced version of financial worker with MCP tool call logging."""
    from langchain_core.messages import HumanMessage, SystemMessage

    start_time = time.time()
    node_name = "financial_worker"
    error = None
    output_state = {}

    try:
        task: Task = state["task"]
        mcp_client = get_mcp_client()

        # Step 1: Plan tool calls
        plan_start = time.time()
        planning_messages = [
            SystemMessage(content=FINANCIAL_WORKER_PROMPT),
            HumanMessage(content=f"""
Task: {task.instruction}
Task ID: {task.task_id}

Determine which MCP tools to call and with what parameters.
Return a JSON array of tool calls: [{{"tool": "name", "args": {{}}}}]
""")
        ]

        tool_plan_response = await llm.ainvoke(planning_messages)

        # Parse tool plan
        try:
            tool_calls = json.loads(tool_plan_response.content)
        except json.JSONDecodeError:
            content = tool_plan_response.content
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                json_str = content.split("```")[1].split("```")[0]
            else:
                json_str = content
            tool_calls = json.loads(json_str.strip())

        tracer.record_tool_call(
            tool_name="llm_plan_tools",
            arguments={"task": task.instruction},
            result={"planned_tools": [c.get("tool") for c in tool_calls]},
            start_time=plan_start,
            end_time=time.time(),
        )

        # Step 2: Execute MCP tool calls with tracing
        raw_results = {}
        for call in tool_calls:
            tool_name = call.get("tool")
            tool_args = call.get("args", {})
            tool_start = time.time()
            tool_error = None

            try:
                if tool_name == "get_stock_info":
                    result = await mcp_client.get_stock_info(tool_args.get("ticker"))
                elif tool_name == "get_company_financials":
                    result = await mcp_client.get_company_financials(
                        tool_args.get("ticker"),
                        tool_args.get("limit", 4)
                    )
                elif tool_name == "get_stock_aggregates":
                    result = await mcp_client.get_stock_aggregates(
                        tool_args.get("ticker"),
                        tool_args.get("start_date"),
                        tool_args.get("end_date"),
                        tool_args.get("timespan", "day")
                    )
                else:
                    result = await mcp_client.call_tool(tool_name, tool_args)
                    result = json.loads(result)

                raw_results[tool_name] = result

            except Exception as e:
                tool_error = str(e)
                raw_results[tool_name] = {"error": tool_error}

            tracer.record_tool_call(
                tool_name=f"mcp_{tool_name}",
                arguments=tool_args,
                result=raw_results.get(tool_name),
                start_time=tool_start,
                end_time=time.time(),
                error=tool_error,
            )

        # Step 3: Structure results
        struct_start = time.time()
        structuring_messages = [
            SystemMessage(content=FINANCIAL_WORKER_PROMPT),
            HumanMessage(content=f"""
Task: {task.instruction}

Raw data from MCP tools:
{json.dumps(raw_results, indent=2, default=str)}

Structure this data into a FinancialMetrics object.
Extract and calculate all available metrics.
""")
        ]

        financial_metrics: FinancialMetrics = await financial_structuring_llm.ainvoke(
            structuring_messages
        )

        tracer.record_tool_call(
            tool_name="llm_structure_output",
            arguments={"task_id": task.task_id},
            result={"ticker": financial_metrics.ticker, "has_data": financial_metrics.current_price is not None},
            start_time=struct_start,
            end_time=time.time(),
        )

        output_state = {
            "task_results": {task.task_id: financial_metrics.model_dump()},
            "completed_tasks": [task.task_id]
        }

        return output_state

    except Exception as e:
        error = str(e)
        raise
    finally:
        tracer.record_node_execution(
            node_name=node_name,
            input_state={"task_id": task.task_id, "instruction": task.instruction},
            output_state=output_state,
            start_time=start_time,
            end_time=time.time(),
            error=error,
        )


# =============================================================================
# Traced Research Worker Node
# =============================================================================

RESEARCH_WORKER_PROMPT = f"""You are a Research Analyst. Your job is to:
1. Call MCP tools to fetch news and sentiment data
2. Analyze sentiment and extract key themes
3. Structure the analysis into NewsSentiment format

{RESEARCH_TOOLS_DESCRIPTION}

## Output Format
You must return a valid NewsSentiment object with these fields:
- ticker: string
- sentiment_score: float (-1.0 to 1.0)
- sentiment_label: "positive" | "neutral" | "negative"
- key_themes: list of strings
- risk_signals: list of strings
- opportunity_signals: list of strings
- news_count: int
"""


async def traced_research_worker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Traced version of research worker with MCP tool call logging."""
    from langchain_core.messages import HumanMessage, SystemMessage

    start_time = time.time()
    node_name = "research_worker"
    error = None
    output_state = {}

    try:
        task: Task = state["task"]
        mcp_client = get_mcp_client()

        # Step 1: Plan tool calls
        plan_start = time.time()
        planning_messages = [
            SystemMessage(content=RESEARCH_WORKER_PROMPT),
            HumanMessage(content=f"""
Task: {task.instruction}
Task ID: {task.task_id}

Determine which MCP tools to call and with what parameters.
Return a JSON array of tool calls: [{{"tool": "name", "args": {{}}}}]
""")
        ]

        tool_plan_response = await llm.ainvoke(planning_messages)

        try:
            tool_calls = json.loads(tool_plan_response.content)
        except json.JSONDecodeError:
            content = tool_plan_response.content
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                json_str = content.split("```")[1].split("```")[0]
            else:
                json_str = content
            tool_calls = json.loads(json_str.strip())

        tracer.record_tool_call(
            tool_name="llm_plan_tools",
            arguments={"task": task.instruction},
            result={"planned_tools": [c.get("tool") for c in tool_calls]},
            start_time=plan_start,
            end_time=time.time(),
        )

        # Step 2: Execute MCP tool calls
        raw_results = {}
        for call in tool_calls:
            tool_name = call.get("tool")
            tool_args = call.get("args", {})
            tool_start = time.time()
            tool_error = None

            try:
                if tool_name == "get_ticker_news":
                    result = await mcp_client.get_ticker_news(
                        tool_args.get("ticker"),
                        tool_args.get("limit", 10)
                    )
                elif tool_name == "search_tickers":
                    result = await mcp_client.search_tickers(
                        tool_args.get("keyword"),
                        tool_args.get("limit", 10)
                    )
                else:
                    result = await mcp_client.call_tool(tool_name, tool_args)
                    result = json.loads(result)

                raw_results[tool_name] = result

            except Exception as e:
                tool_error = str(e)
                raw_results[tool_name] = {"error": tool_error}

            tracer.record_tool_call(
                tool_name=f"mcp_{tool_name}",
                arguments=tool_args,
                result=raw_results.get(tool_name),
                start_time=tool_start,
                end_time=time.time(),
                error=tool_error,
            )

        # Step 3: Structure results
        struct_start = time.time()
        structuring_messages = [
            SystemMessage(content=RESEARCH_WORKER_PROMPT),
            HumanMessage(content=f"""
Task: {task.instruction}

Raw news data from MCP tools:
{json.dumps(raw_results, indent=2, default=str)}

Analyze this data and structure into NewsSentiment:
1. Calculate overall sentiment score (-1 to 1)
2. Identify key themes
3. Extract risk and opportunity signals
""")
        ]

        news_sentiment: NewsSentiment = await sentiment_structuring_llm.ainvoke(
            structuring_messages
        )

        tracer.record_tool_call(
            tool_name="llm_structure_output",
            arguments={"task_id": task.task_id},
            result={"ticker": news_sentiment.ticker, "sentiment": news_sentiment.sentiment_label},
            start_time=struct_start,
            end_time=time.time(),
        )

        output_state = {
            "task_results": {task.task_id: news_sentiment.model_dump()},
            "completed_tasks": [task.task_id]
        }

        return output_state

    except Exception as e:
        error = str(e)
        raise
    finally:
        tracer.record_node_execution(
            node_name=node_name,
            input_state={"task_id": task.task_id, "instruction": task.instruction},
            output_state=output_state,
            start_time=start_time,
            end_time=time.time(),
            error=error,
        )


# =============================================================================
# Traced Advisor Node
# =============================================================================

async def traced_advisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Traced version of advisor node."""
    from langchain_core.messages import HumanMessage, SystemMessage

    start_time = time.time()
    node_name = "advisor"
    error = None
    output_state = {}

    try:
        task: Task = state["task"]
        task_results: Dict[str, Any] = state.get("task_results", {})
        user_query: str = state.get("user_query", "")

        # Build context packet
        financial_data = {}
        news_data = {}

        for task_id, result in task_results.items():
            if "financial" in task_id or (isinstance(result, dict) and "pe_ratio" in result):
                ticker = result.get("ticker", "unknown")
                financial_data[ticker] = result
            elif "research" in task_id or (isinstance(result, dict) and "sentiment_score" in result):
                ticker = result.get("ticker", "unknown")
                news_data[ticker] = result

        context = AdvisorContextPacket(
            user_query=user_query,
            financial_data=financial_data,
            news_data=news_data
        )

        # Generate report
        messages = [
            SystemMessage(content=ADVISOR_PROMPT),
            HumanMessage(content=f"""
User Query: {user_query}

Financial Data:
{json.dumps(context.financial_data, indent=2, default=str)}

News & Sentiment Data:
{json.dumps(context.news_data, indent=2, default=str)}

Generate a comprehensive investment report.
""")
        ]

        report: InvestmentReport = await advisor_structuring_llm.ainvoke(messages)

        output_state = {
            "final_report": report,
            "completed_tasks": [task.task_id]
        }

        # Set final report in tracer
        tracer.set_final_report(report.model_dump())

        tracer.record_tool_call(
            tool_name="llm_generate_report",
            arguments={"user_query": user_query, "data_sources": list(financial_data.keys())},
            result={"report_title": report.report_title, "confidence": report.confidence_level},
            start_time=start_time,
            end_time=time.time(),
        )

        return output_state

    except Exception as e:
        error = str(e)
        raise
    finally:
        tracer.record_node_execution(
            node_name=node_name,
            input_state={"task_id": task.task_id, "available_data": list(task_results.keys())},
            output_state=output_state,
            start_time=start_time,
            end_time=time.time(),
            error=error,
        )
