"""MCP Client for connecting to Polygon MCP Server.

This module provides async functions to interact with Polygon MCP Server
via the Model Context Protocol (MCP).
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class PolygonMCPClient:
    """Async MCP Client for Polygon financial data."""

    def __init__(self, server_script_path: str | None = None):
        """Initialize MCP client.

        Args:
            server_script_path: Path to polygon_server.py. If None, uses default.
        """
        if server_script_path is None:
            # Default to project root
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            server_script_path = os.path.join(project_root, "polygon_server.py")

        self.server_params = StdioServerParameters(
            command="python",
            args=[server_script_path],
            env={**os.environ, "POLYGON_API_KEY": os.getenv("POLYGON_API_KEY", "")}
        )

    @asynccontextmanager
    async def _get_session(self) -> AsyncGenerator[ClientSession, None]:
        """Get an MCP client session."""
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools from MCP server."""
        async with self._get_session() as session:
            tools = await session.list_tools()
            return [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema
                }
                for tool in tools.tools
            ]

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Call a tool on the MCP server.

        Args:
            tool_name: Name of the tool to call
            arguments: Tool arguments

        Returns:
            Tool result as string (JSON)
        """
        async with self._get_session() as session:
            result = await session.call_tool(tool_name, arguments=arguments)
            # Extract text content from result
            if result.content:
                return result.content[0].text
            return "{}"

    async def get_stock_info(self, ticker: str) -> Dict[str, Any]:
        """Get stock information via MCP.

        Args:
            ticker: Stock ticker symbol

        Returns:
            Parsed JSON response
        """
        result = await self.call_tool("get_stock_info", {"ticker": ticker})
        return json.loads(result)

    async def get_company_financials(
        self,
        ticker: str,
        limit: int = 4
    ) -> List[Dict[str, Any]]:
        """Get company financials via MCP.

        Args:
            ticker: Stock ticker symbol
            limit: Number of quarters to fetch

        Returns:
            List of financial records
        """
        result = await self.call_tool(
            "get_company_financials",
            {"ticker": ticker, "limit": limit}
        )
        data = json.loads(result)
        if isinstance(data, dict) and "error" in data:
            return []
        return data if isinstance(data, list) else [data]

    async def get_stock_aggregates(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        timespan: str = "day"
    ) -> List[Dict[str, Any]]:
        """Get stock price aggregates via MCP.

        Args:
            ticker: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            timespan: Time granularity

        Returns:
            List of price aggregates
        """
        result = await self.call_tool(
            "get_stock_aggregates",
            {
                "ticker": ticker,
                "start_date": start_date,
                "end_date": end_date,
                "timespan": timespan
            }
        )
        data = json.loads(result)
        if isinstance(data, dict) and "error" in data:
            return []
        return data if isinstance(data, list) else []

    async def get_ticker_news(
        self,
        ticker: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get ticker news via MCP.

        Args:
            ticker: Stock ticker symbol
            limit: Number of news items

        Returns:
            List of news items
        """
        result = await self.call_tool(
            "get_ticker_news",
            {"ticker": ticker, "limit": limit}
        )
        data = json.loads(result)
        if isinstance(data, dict) and "error" in data:
            return []
        return data if isinstance(data, list) else []

    async def search_tickers(
        self,
        keyword: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Search tickers by keyword via MCP.

        Args:
            keyword: Search keyword
            limit: Number of results

        Returns:
            List of ticker matches
        """
        result = await self.call_tool(
            "search_tickers",
            {"keyword": keyword, "limit": limit}
        )
        data = json.loads(result)
        if isinstance(data, dict) and "error" in data:
            return []
        return data if isinstance(data, list) else []


# Global client instance (lazy initialization)
_mcp_client: PolygonMCPClient | None = None


def get_mcp_client() -> PolygonMCPClient:
    """Get or create global MCP client instance."""
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = PolygonMCPClient()
    return _mcp_client


async def close_mcp_client():
    """Close global MCP client."""
    global _mcp_client
    _mcp_client = None
