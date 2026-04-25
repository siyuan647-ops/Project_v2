#!/usr/bin/env python3
"""Stream test - 流式显示分析过程"""

import asyncio
import json
import sys
from pathlib import Path

import httpx


async def stream_analyze(query: str, tickers: list):
    """流式分析测试"""
    url = "http://localhost:8000/api/analyze/stream"

    print("=" * 60)
    print(f"Query: {query}")
    print(f"Tickers: {tickers}")
    print("=" * 60)
    print()

    try:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                url,
                json={"query": query, "tickers": tickers},
                headers={"Content-Type": "application/json"},
                timeout=120
            ) as response:
                if response.status_code != 200:
                    print(f"Error: {response.status_code}")
                    return

                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]  # Remove "data: " prefix
                        try:
                            event = json.loads(data_str)
                            print_event(event)
                        except json.JSONDecodeError:
                            print(f"Raw: {data_str[:100]}")

    except Exception as e:
        print(f"Failed: {e}")


def print_event(event: dict):
    """打印事件"""
    event_type = event.get("type", "unknown")

    if event_type == "start":
        print("[START] Analysis started")

    elif event_type == "node_complete":
        node = event.get("data", {})
        node_name = node.get("node_name", "unknown")
        print(f"[NODE] {node_name} completed")

    elif event_type == "tool_call":
        tool = event.get("data", {})
        tool_name = tool.get("tool_name", "unknown")
        args = tool.get("arguments", {})
        print(f"[TOOL] {tool_name}({args})")

    elif event_type == "complete":
        print()
        print("=" * 60)
        print("[COMPLETE] Analysis finished!")
        if event.get("report_title"):
            print(f"Title: {event['report_title']}")

    else:
        # Print other events
        print(f"[{event_type.upper()}] {str(event)[:200]}")


async def main():
    # 默认测试
    query = sys.argv[1] if len(sys.argv) > 1 else "AAPL的市盈率是多少？"
    tickers = [sys.argv[2]] if len(sys.argv) > 2 else ["AAPL"]

    await stream_analyze(query, tickers)


if __name__ == "__main__":
    asyncio.run(main())
