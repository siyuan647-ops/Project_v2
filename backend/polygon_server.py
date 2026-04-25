"""Polygon.io MCP Server.

This module implements a Model Context Protocol (MCP) server that provides
tools for accessing Polygon.io financial data.
"""

import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolRequest, ListToolsRequest, TextContent, Tool

POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "")
POLYGON_BASE_URL = "https://api.polygon.io"

app = Server("polygon-mcp")


async def polygon_request(endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
    """Make a request to Polygon.io API.

    Args:
        endpoint: API endpoint path (without base URL)
        params: Optional query parameters

    Returns:
        JSON response as dict
    """
    if not POLYGON_API_KEY:
        return {"error": "POLYGON_API_KEY not configured"}

    url = f"{POLYGON_BASE_URL}/{endpoint.lstrip('/')}"
    headers = {"Authorization": f"Bearer {POLYGON_API_KEY}"}

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, headers=headers, params=params or {}, timeout=30.0)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP {e.response.status_code}: {e.response.text}"}
        except Exception as e:
            return {"error": str(e)}


@app.list_tools()
async def list_tools(request: ListToolsRequest) -> List[Tool]:
    """List available Polygon.io tools."""
    return [
        Tool(
            name="get_stock_info",
            description="Get basic stock information and current price for a ticker",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol (e.g., AAPL, TSLA)"
                    }
                },
                "required": ["ticker"]
            }
        ),
        Tool(
            name="get_company_financials",
            description="Get company financial statements (income statement, balance sheet, cash flow)",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of quarters to fetch (default: 4)",
                        "default": 4
                    }
                },
                "required": ["ticker"]
            }
        ),
        Tool(
            name="get_stock_aggregates",
            description="Get stock price aggregates (OHLCV) for a date range",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date (YYYY-MM-DD)"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date (YYYY-MM-DD)"
                    },
                    "timespan": {
                        "type": "string",
                        "description": "Time granularity: day, hour, minute (default: day)",
                        "enum": ["minute", "hour", "day", "week", "month", "quarter", "year"],
                        "default": "day"
                    }
                },
                "required": ["ticker", "start_date", "end_date"]
            }
        ),
        Tool(
            name="get_ticker_news",
            description="Get news articles for a specific ticker",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of news items to fetch (default: 10)",
                        "default": 10
                    }
                },
                "required": ["ticker"]
            }
        ),
        Tool(
            name="search_tickers",
            description="Search for tickers by keyword or company name",
            inputSchema={
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "Search keyword or company name"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of results (default: 10)",
                        "default": 10
                    }
                },
                "required": ["keyword"]
            }
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict = None) -> List[TextContent]:
    """Execute a Polygon.io tool."""
    tool_name = name
    arguments = arguments or {}

    result: Dict[str, Any] = {}

    if tool_name == "get_stock_info":
        ticker = arguments.get("ticker", "").upper()
        if not ticker:
            result = {"error": "Ticker is required"}
        else:
            # Get ticker details and previous close
            details = await polygon_request(f"/v3/reference/tickers/{ticker}")
            prev_close = await polygon_request(f"/v2/aggs/ticker/{ticker}/prev")

            result = {
                "ticker": ticker,
                "name": details.get("results", {}).get("name") if "results" in details else None,
                "market_cap": details.get("results", {}).get("market_cap") if "results" in details else None,
                "locale": details.get("results", {}).get("locale") if "results" in details else None,
                "currency": details.get("results", {}).get("currency_name") if "results" in details else None,
                "close_price": prev_close.get("results", [{}])[0].get("c") if "results" in prev_close else None,
                "volume": prev_close.get("results", [{}])[0].get("v") if "results" in prev_close else None,
            }

    elif tool_name == "get_company_financials":
        ticker = arguments.get("ticker", "").upper()
        limit = arguments.get("limit", 4)
        if not ticker:
            result = {"error": "Ticker is required"}
        else:
            data = await polygon_request(
                f"/vX/reference/financials",
                {"ticker": ticker, "limit": limit}
            )
            if "results" in data:
                result = data["results"]
            else:
                result = data

    elif tool_name == "get_stock_aggregates":
        ticker = arguments.get("ticker", "").upper()
        start_date = arguments.get("start_date", "")
        end_date = arguments.get("end_date", "")
        timespan = arguments.get("timespan", "day")

        if not ticker or not start_date or not end_date:
            result = {"error": "Ticker, start_date, and end_date are required"}
        else:
            # Convert dates to format Polygon expects
            data = await polygon_request(
                f"/v2/aggs/ticker/{ticker}/range/1/{timespan}/{start_date}/{end_date}"
            )
            if "results" in data:
                result = data["results"]
            else:
                result = data

    elif tool_name == "get_ticker_news":
        ticker = arguments.get("ticker", "").upper()
        limit = arguments.get("limit", 10)
        if not ticker:
            result = {"error": "Ticker is required"}
        else:
            data = await polygon_request(
                "/v2/reference/news",
                {"ticker": ticker, "limit": limit}
            )
            if "results" in data:
                result = [
                    {
                        "title": item.get("title"),
                        "publisher": item.get("publisher", {}).get("name"),
                        "published_utc": item.get("published_utc"),
                        "description": item.get("description"),
                        "article_url": item.get("article_url"),
                        "keywords": item.get("keywords", []),
                    }
                    for item in data["results"]
                ]
            else:
                result = data

    elif tool_name == "search_tickers":
        keyword = arguments.get("keyword", "")
        limit = arguments.get("limit", 10)
        if not keyword:
            result = {"error": "Keyword is required"}
        else:
            data = await polygon_request(
                "/v3/reference/tickers",
                {"search": keyword, "limit": limit, "active": "true"}
            )
            if "results" in data:
                result = [
                    {
                        "ticker": item.get("ticker"),
                        "name": item.get("name"),
                        "market": item.get("market"),
                        "locale": item.get("locale"),
                        "type": item.get("type"),
                    }
                    for item in data["results"]
                ]
            else:
                result = data

    else:
        result = {"error": f"Unknown tool: {tool_name}"}

    return [TextContent(type="text", text=json.dumps(result, default=str))]


async def main():
    """Run the Polygon MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
