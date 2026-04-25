"""MCP Tools wrapped as LangChain Tools for bind_tools support.

This module provides native LangChain Tool wrappers for Polygon MCP Server tools,
enabling proper bind_tools() integration with structured output enforcement.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.mcp_client import get_mcp_client


# =============================================================================
# Tool Input Schemas (Pydantic models for structured args)
# =============================================================================

class GetStockInfoInput(BaseModel):
    """Input for get_stock_info tool."""
    ticker: str = Field(description="Stock ticker symbol (e.g., AAPL, TSLA)")


class GetCompanyFinancialsInput(BaseModel):
    """Input for get_company_financials tool."""
    ticker: str = Field(description="Stock ticker symbol")
    limit: int = Field(default=4, description="Number of quarters to fetch (default: 4)")


class GetStockAggregatesInput(BaseModel):
    """Input for get_stock_aggregates tool."""
    ticker: str = Field(description="Stock ticker symbol")
    start_date: str = Field(description="Start date (YYYY-MM-DD)")
    end_date: str = Field(description="End date (YYYY-MM-DD)")
    timespan: str = Field(default="day", description="Time granularity: day, hour, week, month")


class GetTickerNewsInput(BaseModel):
    """Input for get_ticker_news tool."""
    ticker: str = Field(description="Stock ticker symbol")
    limit: int = Field(default=10, description="Number of news items (default: 10)")


class SearchTickersInput(BaseModel):
    """Input for search_tickers tool."""
    keyword: str = Field(description="Search keyword or company name")
    limit: int = Field(default=10, description="Number of results (default: 10)")


# =============================================================================
# LangChain Tool Implementations
# =============================================================================

class GetStockInfoTool(BaseTool):
    """Get basic stock information and current price for a ticker."""

    name: str = "get_stock_info"
    description: str = """Get basic stock information and current price for a ticker.

Returns: name, market_cap, locale, currency, close_price, volume.
Use this for basic stock lookup and current pricing."""
    args_schema: Type[BaseModel] = GetStockInfoInput

    async def _arun(self, ticker: str) -> str:
        """Execute the tool."""
        client = get_mcp_client()
        result = await client.get_stock_info(ticker)
        return json.dumps(result, default=str)

    def _run(self, ticker: str) -> str:
        """Synchronous execution (not implemented)."""
        raise NotImplementedError("Use async version")


class GetCompanyFinancialsTool(BaseTool):
    """Get company financial statements (income, balance sheet, cash flow)."""

    name: str = "get_company_financials"
    description: str = """Get company financial statements including income statement,
balance sheet, and cash flow data.

Returns: List of quarterly financial records.
Use this for detailed financial analysis, calculating ratios, etc."""
    args_schema: Type[BaseModel] = GetCompanyFinancialsInput

    async def _arun(self, ticker: str, limit: int = 4) -> str:
        """Execute the tool."""
        client = get_mcp_client()
        result = await client.get_company_financials(ticker, limit)
        return json.dumps(result, default=str)

    def _run(self, ticker: str, limit: int = 4) -> str:
        """Synchronous execution (not implemented)."""
        raise NotImplementedError("Use async version")


class GetStockAggregatesTool(BaseTool):
    """Get stock price aggregates (OHLCV) for a date range."""

    name: str = "get_stock_aggregates"
    description: str = """Get stock price aggregates (Open, High, Low, Close, Volume)
for a specified date range.

Returns: List of price bars for technical analysis.
Use this for price history, charts, technical indicators."""
    args_schema: Type[BaseModel] = GetStockAggregatesInput

    async def _arun(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        timespan: str = "day"
    ) -> str:
        """Execute the tool."""
        client = get_mcp_client()
        result = await client.get_stock_aggregates(ticker, start_date, end_date, timespan)
        return json.dumps(result, default=str)

    def _run(self, ticker: str, start_date: str, end_date: str, timespan: str = "day") -> str:
        """Synchronous execution (not implemented)."""
        raise NotImplementedError("Use async version")


class GetTickerNewsTool(BaseTool):
    """Get news articles for a specific ticker."""

    name: str = "get_ticker_news"
    description: str = """Get recent news articles for a specific stock ticker.

Returns: News articles with title, publisher, published time, description, keywords.
Use this for sentiment analysis, event detection, market reaction."""
    args_schema: Type[BaseModel] = GetTickerNewsInput

    async def _arun(self, ticker: str, limit: int = 10) -> str:
        """Execute the tool."""
        client = get_mcp_client()
        result = await client.get_ticker_news(ticker, limit)
        return json.dumps(result, default=str)

    def _run(self, ticker: str, limit: int = 10) -> str:
        """Synchronous execution (not implemented)."""
        raise NotImplementedError("Use async version")


class SearchTickersTool(BaseTool):
    """Search for tickers by keyword or company name."""

    name: str = "search_tickers"
    description: str = """Search for stock tickers by company name or keyword.

Returns: List of matching tickers with name, market, type.
Use this when you need to find the ticker symbol for a company,
or when the user mentions a company name instead of a ticker."""
    args_schema: Type[BaseModel] = SearchTickersInput

    async def _arun(self, keyword: str, limit: int = 10) -> str:
        """Execute the tool."""
        client = get_mcp_client()
        result = await client.search_tickers(keyword, limit)
        return json.dumps(result, default=str)

    def _run(self, keyword: str, limit: int = 10) -> str:
        """Synchronous execution (not implemented)."""
        raise NotImplementedError("Use async version")


# =============================================================================
# Tool Registry
# =============================================================================

def get_mcp_tools() -> List[BaseTool]:
    """Get all MCP tools as LangChain Tool objects.

    Returns:
        List of BaseTool instances ready for bind_tools()
    """
    return [
        GetStockInfoTool(),
        GetCompanyFinancialsTool(),
        GetStockAggregatesTool(),
        GetTickerNewsTool(),
        SearchTickersTool(),
    ]


def get_financial_tools() -> List[BaseTool]:
    """Get financial analysis tools."""
    return [
        GetStockInfoTool(),
        GetCompanyFinancialsTool(),
        GetStockAggregatesTool(),
    ]


def get_research_tools() -> List[BaseTool]:
    """Get research/news analysis tools."""
    return [
        GetTickerNewsTool(),
        SearchTickersTool(),
    ]


# Global tool instances for convenience
TOOLS = get_mcp_tools()
FINANCIAL_TOOLS = get_financial_tools()
RESEARCH_TOOLS = get_research_tools()
