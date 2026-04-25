"""LangGraph Nodes for Multi-Agent Financial System using bind_tools.

This module uses LangChain's bind_tools() mechanism to enforce structured
output from LLMs, eliminating manual JSON parsing errors.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Send

from app.config import settings
from app.schemas.models import (
    AdvisorContextPacket,
    FinancialMetrics,
    InvestmentReport,
    NewsSentiment,
    Plan,
    Task,
)
from app.tools.mcp_tools import FINANCIAL_TOOLS, RESEARCH_TOOLS

# Initialize LLM with tool binding capability
_api_key = settings.OPENAI_API_KEY or settings.KIMI_API_KEY
_base_url = settings.OPENAI_BASE_URL or settings.KIMI_BASE_URL

llm = ChatOpenAI(
    model=settings.MODEL_NAME,
    api_key=_api_key,
    base_url=_base_url,
    temperature=1.0,
)

# LLM with structured output for final reports (no tools needed)
financial_structuring_llm = llm.with_structured_output(FinancialMetrics)
sentiment_structuring_llm = llm.with_structured_output(NewsSentiment)
advisor_structuring_llm = llm.with_structured_output(InvestmentReport)


# =============================================================================
# Planner Node
# =============================================================================

PLANNER_SYSTEM_PROMPT = """You are a professional financial research planner that outputs STRICTLY VALID JSON matching the Pydantic Plan schema.

# MANDATORY OUTPUT SCHEMA (FOLLOW THESE FIELDS EXACTLY)
You MUST return a JSON object with TWO top-level fields:
1. tasks: Array of Task objects (REQUIRED)
2. reasoning: String explaining your plan logic (REQUIRED)

## EACH Task OBJECT MUST CONTAIN THESE EXACT FIELDS (NO EXCEPTIONS)
- task_id: Unique ID, format: {agent_role}_{number} (e.g., financial_1, research_1, advisor_1)
- agent_role: ONLY ONE OF THESE VALUES: financial | research | advisor
- instruction: Detailed task with: 1) Exact ticker symbol, 2) Data to analyze, 3) Time range (if applicable)
- depends_on: List of task_ids (empty array [] if no dependencies)

# CORE BUSINESS RULES & QUERY ROUTING
You must dynamically adjust your task plan based on the TYPE of user query:

1. SPECIFIC COMPANIES (e.g., "Apple", "TSLA and MSFT"):
   - AUTOMATICALLY map names to tickers using your built-in knowledge (e.g., Apple → AAPL). NO NEED for extra ticker search tasks!
   - Dispatch parallel Financial and Research tasks for these specific tickers.

2. SECTOR / THEME QUERIES (e.g., "EV stocks", "Top AI companies", "Best banks"):
   - DO NOT hallucinate a random list of tickers.
   - Instruct the Worker agents to FIRST search for the top tickers in this sector, and THEN perform the analysis.
   - Example instruction: "Search for top EV stocks, then get their key financial metrics."

3. MACRO / INDUSTRY QUERIES (e.g., "How is the semiconductor industry doing?"):
   - Focus heavily on the Research agent to gather sector news and macro sentiment.
   - For the Financial agent, instruct it to analyze the relevant Sector ETF (e.g., SMH for semiconductors, XLF for financials) as a proxy for the industry.

4. DEPENDENCIES & PARALLELISM:
   - Financial and Research tasks CAN and SHOULD run in PARALLEL.
   - The advisor task MUST be the final step and depend on ALL prior data collection tasks.
   - DO NOT use "id" — ONLY use "task_id" as the field name. All fields are required.

# EXAMPLE VALID JSON OUTPUTS

Example 1: Specific Companies
User query: "Is Apple a good investment?"
{
  "tasks": [
    {
      "task_id": "financial_1",
      "agent_role": "financial",
      "instruction": "Get AAPL financial metrics including P/E ratio, market cap, revenue growth, profit margin",
      "depends_on": []
    },
    {
      "task_id": "research_1",
      "agent_role": "research",
      "instruction": "Get AAPL recent news, market sentiment and analyst ratings from the past 3 months",
      "depends_on": []
    },
    {
      "task_id": "advisor_1",
      "agent_role": "advisor",
      "instruction": "Synthesize AAPL financial data and news sentiment to provide investment recommendation",
      "depends_on": ["financial_1", "research_1"]
    }
  ],
  "reasoning": "Specific company identified. Mapped Apple to AAPL. Financial and research tasks run in parallel. Advisor task waits for all data collection."
}

Example 2: Sector/Theme Query
User query: "Analyze the top EV stocks right now."
{
  "tasks": [
    {
      "task_id": "financial_1",
      "agent_role": "financial",
      "instruction": "Search for top EV (Electric Vehicle) stocks, then get their current P/E ratios and revenue growth for comparison.",
      "depends_on": []
    },
    {
      "task_id": "research_1",
      "agent_role": "research",
      "instruction": "Search for top EV stocks, then analyze recent industry news and sentiment regarding demand and supply chain.",
      "depends_on": []
    },
    {
      "task_id": "advisor_1",
      "agent_role": "advisor",
      "instruction": "Synthesize the EV sector financial comparison and news sentiment into a sector investment report.",
      "depends_on": ["financial_1", "research_1"]
    }
  ],
  "reasoning": "User asked for a sector theme. Delegated ticker discovery to the worker agents before data extraction."
}

Example 3: Macro/Industry Query
User query: "What is the outlook for the semiconductor industry?"
{
  "tasks": [
    {
      "task_id": "financial_1",
      "agent_role": "financial",
      "instruction": "Get financial metrics and price trends for the semiconductor sector ETF (e.g., SMH or SOXX) as an industry proxy.",
      "depends_on": []
    },
    {
      "task_id": "research_1",
      "agent_role": "research",
      "instruction": "Get recent news and macro sentiment for the semiconductor industry, focusing on AI demand and fab capacities.",
      "depends_on": []
    },
    {
      "task_id": "advisor_1",
      "agent_role": "advisor",
      "instruction": "Provide a comprehensive outlook for the semiconductor industry based on ETF performance and macro news.",
      "depends_on": ["financial_1", "research_1"]
    }
  ],
  "reasoning": "Pure industry query without specific companies. Using Sector ETFs for financial data and focusing on macro news."
}
"""

async def planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate execution plan from user query using structured output."""
    user_query = state["user_query"]

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Create a task plan for this query: {user_query}")
    ]

    # Use structured output - Pydantic model enforces the schema
    planning_llm = llm.with_structured_output(Plan)
    plan = await planning_llm.ainvoke(messages)

    return {"plan": plan}


# =============================================================================
# Financial Worker Node with bind_tools
# =============================================================================

FINANCIAL_WORKER_PROMPT = """You are a Financial Data Analyst. Your job is to:
1. Call MCP tools to fetch raw financial data
2. Analyze the data and extract key financial metrics
3. Return structured financial metrics

## Available Tools
You have access to these financial data tools:
- get_stock_info: Get basic stock info (price, market cap, volume)
- get_company_financials: Get financial statements (income, balance sheet, cash flow)
- get_stock_aggregates: Get price history (OHLCV) for a date range

## Your Task
Based on the instruction, call the appropriate tools to gather data,
then analyze and return structured financial metrics including:
- ticker, current_price, market_cap, pe_ratio, pb_ratio
- revenue_growth, profit_margin, debt_to_equity
- financial_health_score (0-100)

## Important
- ALWAYS use the tools provided to get real data
- Do not make up or hallucinate financial data
- If data is unavailable, set the field to null
"""


async def financial_worker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute financial analysis task using bind_tools."""
    task: Task = state["task"]

    # Bind financial tools to LLM - this forces the model to use tools
    llm_with_tools = llm.bind_tools(FINANCIAL_TOOLS)

    messages = [
        SystemMessage(content=FINANCIAL_WORKER_PROMPT),
        HumanMessage(content=f"Task: {task.instruction}\n\nExecute this task by calling the appropriate tools.")
    ]

    # Step 1: Let LLM decide which tools to call
    # The model is forced to output tool calls in proper format
    response = await llm_with_tools.ainvoke(messages)

    # Step 2: Execute tool calls
    tool_results = []
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Find and execute the tool
            tool_result = await _execute_tool(tool_name, tool_args, FINANCIAL_TOOLS)
            tool_results.append({
                "tool": tool_name,
                "args": tool_args,
                "result": tool_result
            })

            # Add tool result to messages for context
            messages.append(ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            ))

    # Step 3: Get final structured output
    # Now ask the model to structure the results
    structuring_messages = [
        SystemMessage(content=FINANCIAL_WORKER_PROMPT),
        HumanMessage(content=f"""
Task: {task.instruction}

Tool results:
{json.dumps(tool_results, indent=2, default=str)}

Based on this data, extract and return structured FinancialMetrics.
""")
    ]

    try:
        financial_metrics: FinancialMetrics = await financial_structuring_llm.ainvoke(
            structuring_messages
        )
    except Exception as e:
        # Fallback: if structured output fails, create from raw data
        financial_metrics = _create_fallback_financial_metrics(
            task.instruction, tool_results
        )

    return {
        "task_results": {task.task_id: financial_metrics.model_dump()},
        "completed_tasks": [task.task_id]
    }


# =============================================================================
# Research Worker Node with bind_tools
# =============================================================================

RESEARCH_WORKER_PROMPT = """You are a Research Analyst. Your job is to:
1. Call MCP tools to fetch news and sentiment data
2. Analyze sentiment and extract key themes
3. Return structured sentiment analysis

## Available Tools
You have access to these research tools:
- get_ticker_news: Get recent news articles for a ticker
- search_tickers: Search for companies by name/keyword

## Your Task
Based on the instruction, call the appropriate tools to gather news data,
then analyze and return structured sentiment analysis including:
- ticker, sentiment_score (-1 to 1), sentiment_label
- key_themes, risk_signals, opportunity_signals
- news_count

## Important
- ALWAYS use the tools provided to get real news data
- Analyze actual article content for sentiment
- Do not make up or hallucinate news
"""


async def research_worker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute research analysis task using bind_tools."""
    task: Task = state["task"]

    # Bind research tools to LLM
    llm_with_tools = llm.bind_tools(RESEARCH_TOOLS)

    messages = [
        SystemMessage(content=RESEARCH_WORKER_PROMPT),
        HumanMessage(content=f"Task: {task.instruction}\n\nExecute this task by calling the appropriate tools.")
    ]

    # Step 1: Let LLM decide which tools to call
    response = await llm_with_tools.ainvoke(messages)

    # Step 2: Execute tool calls
    tool_results = []
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            tool_result = await _execute_tool(tool_name, tool_args, RESEARCH_TOOLS)
            tool_results.append({
                "tool": tool_name,
                "args": tool_args,
                "result": tool_result
            })

            messages.append(ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            ))

    # Step 3: Get final structured output
    structuring_messages = [
        SystemMessage(content=RESEARCH_WORKER_PROMPT),
        HumanMessage(content=f"""
Task: {task.instruction}

Tool results:
{json.dumps(tool_results, indent=2, default=str)}

Based on this data, analyze sentiment and return structured NewsSentiment.
""")
    ]

    try:
        news_sentiment: NewsSentiment = await sentiment_structuring_llm.ainvoke(
            structuring_messages
        )
    except Exception as e:
        # Fallback
        news_sentiment = _create_fallback_news_sentiment(
            task.instruction, tool_results
        )

    return {
        "task_results": {task.task_id: news_sentiment.model_dump()},
        "completed_tasks": [task.task_id]
    }


# =============================================================================
# Advisor Node
# =============================================================================

ADVISOR_PROMPT = """You are a Senior Investment Advisor. Your job is to synthesize all research data into a professional investment report.

## Input
You will receive:
- User's original query
- FinancialMetrics for relevant tickers
- NewsSentiment analysis
- Any peer comparisons

## Output Format
Generate a comprehensive InvestmentReport with:
- report_title: Clear, descriptive title
- executive_summary: 2-3 sentence key takeaway
- financial_analysis: Analysis of metrics, valuation, financial health
- sentiment_analysis: News sentiment interpretation
- risk_assessment: Key risks identified
- investment_thesis: Bull case and bear case
- conclusion: Final recommendation with confidence level
- confidence_level: "high" | "medium" | "low"

## Style Guidelines
- Professional, objective tone
- Data-driven conclusions
- Acknowledge uncertainties
- Include both bull and bear perspectives
"""


async def advisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate final investment report."""
    task: Task = state["task"]
    task_results: Dict[str, Any] = state.get("task_results", {})
    user_query: str = state.get("user_query", "")

    # Build context packet
    financial_data = {}
    news_data = {}

    for task_id, result in task_results.items():
        if isinstance(result, dict):
            if "pe_ratio" in result or "current_price" in result:
                ticker = result.get("ticker", "unknown")
                financial_data[ticker] = result
            elif "sentiment_score" in result:
                ticker = result.get("ticker", "unknown")
                news_data[ticker] = result

    context = AdvisorContextPacket(
        user_query=user_query,
        financial_data=financial_data,
        news_data=news_data
    )

    # Generate report with retry logic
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

    try:
        report: InvestmentReport = await advisor_structuring_llm.ainvoke(messages)
    except Exception as e:
        # Fallback: create a simple report from raw data
        report = _create_fallback_report(user_query, financial_data, news_data)

    return {
        "final_report": report,
        "completed_tasks": [task.task_id]
    }


# =============================================================================
# Helper Functions
# =============================================================================

async def _execute_tool(tool_name: str, tool_args: Dict[str, Any], tools: List) -> Any:
    """Execute a tool by name."""
    for tool in tools:
        if tool.name == tool_name:
            return await tool.ainvoke(tool_args)
    raise ValueError(f"Unknown tool: {tool_name}")


def _create_fallback_financial_metrics(instruction: str, tool_results: List[Dict]) -> FinancialMetrics:
    """Create FinancialMetrics from raw tool results when structured output fails."""
    # Extract ticker from instruction or results
    ticker = "unknown"
    for result in tool_results:
        if result["tool"] == "get_stock_info":
            try:
                data = json.loads(result["result"]) if isinstance(result["result"], str) else result["result"]
                ticker = data.get("ticker", ticker)
            except:
                pass

    # Try to extract metrics from results
    current_price = None
    market_cap = None

    for result in tool_results:
        if result["tool"] == "get_stock_info":
            try:
                data = json.loads(result["result"]) if isinstance(result["result"], str) else result["result"]
                current_price = data.get("close_price")
                market_cap = data.get("market_cap")
            except:
                pass

    return FinancialMetrics(
        ticker=ticker,
        current_price=current_price,
        market_cap=market_cap,
        pe_ratio=None,
        pb_ratio=None,
        revenue_growth=None,
        profit_margin=None,
        debt_to_equity=None,
        financial_health_score=None
    )


def _create_fallback_news_sentiment(instruction: str, tool_results: List[Dict]) -> NewsSentiment:
    """Create NewsSentiment from raw tool results when structured output fails."""
    ticker = "unknown"
    news_count = 0

    for result in tool_results:
        if result["tool"] == "get_ticker_news":
            try:
                data = json.loads(result["result"]) if isinstance(result["result"], str) else result["result"]
                if isinstance(data, list):
                    news_count = len(data)
            except:
                pass

    return NewsSentiment(
        ticker=ticker,
        sentiment_score=0.0,
        sentiment_label="neutral",
        key_themes=[],
        risk_signals=[],
        opportunity_signals=[],
        news_count=news_count
    )


def _create_fallback_report(
    user_query: str,
    financial_data: Dict[str, Any],
    news_data: Dict[str, Any]
) -> InvestmentReport:
    """Create a fallback report when structured output fails."""
    tickers = list(financial_data.keys())
    ticker_str = ", ".join(tickers) if tickers else "Unknown"

    return InvestmentReport(
        report_title=f"Investment Analysis: {ticker_str}",
        executive_summary=f"Analysis for query: {user_query}",
        financial_analysis=json.dumps(financial_data, indent=2, default=str),
        sentiment_analysis=json.dumps(news_data, indent=2, default=str),
        risk_assessment="Please review raw data for risk assessment.",
        investment_thesis="Analysis completed with available data.",
        conclusion="Review the financial and sentiment analysis above.",
        confidence_level="low"
    )
