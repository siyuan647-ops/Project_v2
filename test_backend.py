#!/usr/bin/env python3
"""
Backend Integration Test Script
测试内容：
1. MCP 连接测试
2. LangGraph 分析流程测试（简化版）
3. API 端点测试
"""

import asyncio
import os
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from dotenv import load_dotenv

# Load environment
env_path = Path(__file__).parent / "backend" / ".env"
load_dotenv(env_path)

print("=" * 60)
print("Backend Integration Test")
print("=" * 60)

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"


async def test_1_mcp_connection():
    """Test 1: MCP Server Connection"""
    print("\n[Test 1] MCP Connection...")
    try:
        from app.mcp_client import get_mcp_client

        client = get_mcp_client()
        tools = await client.list_tools()
        print(f"  {PASS} Connected! Found {len(tools)} tools")
        print(f"  Tools: {[t['name'] for t in tools]}")
        return True
    except Exception as e:
        print(f"  {FAIL} Failed: {e}")
        return False


async def test_2_mcp_stock_info():
    """Test 2: MCP Tool Call - Get Stock Info"""
    print("\n[Test 2] MCP Tool Call (get_stock_info AAPL)...")
    try:
        from app.mcp_client import get_mcp_client

        client = get_mcp_client()
        result = await client.get_stock_info("AAPL")

        if "error" in result:
            print(f"  {FAIL} API Error: {result['error']}")
            return False

        print(f"  {PASS} Success!")
        print(f"  Name: {result.get('name')}")
        print(f"  Price: ${result.get('close_price')}")
        print(f"  Market Cap: {result.get('market_cap')}")
        return True
    except Exception as e:
        print(f"  {FAIL} Failed: {e}")
        return False


async def test_3_graph_structure():
    """Test 3: LangGraph Structure"""
    print("\n[Test 3] LangGraph Structure...")
    try:
        from app.graph import get_graph

        graph = get_graph()
        print(f"  {PASS} Graph compiled successfully")
        print(f"  Nodes: {list(graph.nodes.keys())}")
        return True
    except Exception as e:
        print(f"  {FAIL} Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_4_simple_analysis():
    """Test 4: Simple Analysis Flow (may take 10-30s)"""
    print("\n[Test 4] Simple Analysis Flow (AAPL)...")
    print("  This may take 10-30 seconds...")
    try:
        from app.graph import get_graph

        graph = get_graph()

        initial_state = {
            "user_query": "What is AAPL's current price and P/E ratio?",
            "tickers": ["AAPL"],
            "plan": None,
            "task_results": {},
            "completed_tasks": [],
            "final_report": None,
            "error_message": None,
        }

        result = await graph.ainvoke(initial_state)

        if result.get("error_message"):
            print(f"  {FAIL} Analysis failed: {result['error_message']}")
            return False

        if result.get("final_report"):
            report = result["final_report"]
            print(f"  {PASS} Analysis complete!")
            if hasattr(report, 'report_title'):
                print(f"  Title: {report.report_title}")
                print(f"  Confidence: {report.confidence_level}")
            else:
                print(f"  Report: {str(report)[:200]}...")
            return True
        else:
            print(f"  {FAIL} No report generated")
            print(f"  Completed tasks: {result.get('completed_tasks', [])}")
            return False

    except Exception as e:
        print(f"  {FAIL} Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_5_api_endpoint():
    """Test 5: FastAPI Endpoint (requires server running)"""
    print("\n[Test 5] API Endpoint /api/health...")
    try:
        import httpx

        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8000/api/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"  {PASS} API is running")
                print(f"  Status: {data.get('status')}")
                print(f"  DB Connected: {data.get('db_connected')}")
                return True
            else:
                print(f"  {FAIL} Status: {response.status_code}")
                return False
    except Exception as e:
        print(f"  {FAIL} Failed (server may not be running): {e}")
        return False


async def main():
    results = []

    # Run tests
    results.append(("MCP Connection", await test_1_mcp_connection()))
    results.append(("MCP Stock Info", await test_2_mcp_stock_info()))
    results.append(("Graph Structure", await test_3_graph_structure()))

    # Ask before running slow test
    print("\n" + "=" * 60)
    response = input("Run full analysis test? (takes 10-30s) [y/N]: ")
    if response.lower() == 'y':
        results.append(("Simple Analysis", await test_4_simple_analysis()))
    else:
        print("Skipping analysis test")
        results.append(("Simple Analysis", "skipped"))

    results.append(("API Endpoint", await test_5_api_endpoint()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    for name, result in results:
        if result is True:
            status = PASS
        elif result is False:
            status = FAIL
        else:
            status = SKIP
        print(f"  {status}: {name}")

    passed = sum(1 for _, r in results if r is True)
    failed = sum(1 for _, r in results if r is False)
    skipped = sum(1 for _, r in results if r == "skipped")

    print(f"\nTotal: {passed} passed, {failed} failed, {skipped} skipped")

    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
