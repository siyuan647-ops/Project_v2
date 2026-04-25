"""Simple visual test runner for LangGraph with full step-by-step output."""

import asyncio
import json
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

sys.path.insert(0, 'd:/project2/backend')


def print_header(title: str):
    """Print section header."""
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_step(step_num: int, title: str, content: Dict[str, Any]):
    """Print a step with formatted content."""
    print()
    print(f"Step {step_num}: {title}")
    print("-" * 80)

    for key, value in content.items():
        if key == "prompt" and value:
            print(f"\n[INPUT - {key.upper()}]")
            print(value[:2000] if len(value) > 2000 else value)

        elif key == "response" and value:
            print(f"\n[OUTPUT - {key.upper()}]")
            response_str = json.dumps(value, indent=2, ensure_ascii=False, default=str)
            print(response_str[:2000] + "..." if len(response_str) > 2000 else response_str)

        elif key == "tools_called" and value:
            print(f"\n[TOOLS CALLED]")
            for tool in value:
                print(f"  -> {tool['name']}: {json.dumps(tool['args'], ensure_ascii=False)}")
                if 'result' in tool:
                    result_str = str(tool['result'])[:200]
                    print(f"     Result: {result_str}...")

        elif key == "structured_output" and value:
            print(f"\n[STRUCTURED OUTPUT]")
            output_str = json.dumps(value, indent=2, ensure_ascii=False, default=str)
            print(output_str[:2000] + "..." if len(output_str) > 2000 else output_str)

        elif key == "state_changes" and value:
            print(f"\n[STATE CHANGES]")
            for change in value:
                print(f"  + {change}")

        elif value:
            print(f"\n{key}: {value}")

    print("-" * 80)


async def test_mcp_detailed():
    """Test MCP with detailed output."""
    print_header("TEST 1: MCP SERVER CONNECTION & TOOL CALLS")

    from app.mcp_client import get_mcp_client

    client = get_mcp_client()

    # Step 1: List tools
    print("\nStep 1.1: Listing available tools...")
    tools = await client.list_tools()

    print(f"\nFound {len(tools)} tools:")
    for tool in tools:
        print(f"  - {tool['name']}: {tool['description'][:60]}...")

    # Step 2: Call get_stock_info
    print_step(1, "MCP Tool Call - get_stock_info", {
        "prompt": "Call get_stock_info with ticker='AAPL'",
        "tools_called": [{"name": "get_stock_info", "args": {"ticker": "AAPL"}}]
    })

    result = await client.get_stock_info("AAPL")

    print_step(2, "MCP Tool Response", {
        "response": result,
        "state_changes": [
            f"Received stock data for AAPL",
            f"Close price: {result.get('close_price')}",
            f"Market cap: {result.get('market_cap')}"
        ]
    })

    # Step 3: Call get_ticker_news
    print_step(3, "MCP Tool Call - get_ticker_news", {
        "prompt": "Call get_ticker_news with ticker='AAPL', limit=3",
        "tools_called": [{"name": "get_ticker_news", "args": {"ticker": "AAPL", "limit": 3}}]
    })

    news = await client.get_ticker_news("AAPL", limit=3)

    print_step(4, "MCP Tool Response", {
        "response": {"news_count": len(news), "first_article": news[0] if news else None},
        "state_changes": [f"Received {len(news)} news articles"]
    })

    return True


async def test_planner_node():
    """Test Planner Node with full visibility."""
    print_header("TEST 2: PLANNER NODE - TASK DECOMPOSITION")

    from app.graph.nodes import planner_node, PLANNER_SYSTEM_PROMPT

    user_query = "比较TSLA和电动车行业其他公司的估值"

    print_step(1, "Planner Input", {
        "prompt": f"[System Prompt]\n{PLANNER_SYSTEM_PROMPT}\n\n[User Query]\nCreate a task plan for: {user_query}",
        "user_query": user_query
    })

    # Execute planner
    state = {"user_query": user_query}
    result = await planner_node(state)

    plan = result.get("plan")

    # Show the output
    tasks_data = []
    if plan and plan.tasks:
        for task in plan.tasks:
            tasks_data.append({
                "task_id": task.task_id,
                "agent_role": task.agent_role,
                "instruction": task.instruction[:100] + "..." if len(task.instruction) > 100 else task.instruction,
                "depends_on": task.depends_on
            })

    print_step(2, "Planner Output (Structured)", {
        "structured_output": {
            "reasoning": plan.reasoning if plan else "N/A",
            "tasks": tasks_data
        },
        "state_changes": [
            f"Generated plan with {len(plan.tasks) if plan else 0} tasks",
            f"Task types: {list(set(t.agent_role for t in plan.tasks)) if plan else []}"
        ]
    })

    # Visualize task DAG
    print("\n[Execution Plan - DAG]")
    if plan and plan.tasks:
        for task in plan.tasks:
            deps = f" (depends on: {task.depends_on})" if task.depends_on else " (no dependencies)"
            print(f"  [{task.agent_role}] {task.task_id}{deps}")
            print(f"    -> {task.instruction[:80]}...")

    return plan


async def test_financial_worker():
    """Test Financial Worker with full trace."""
    print_header("TEST 3: FINANCIAL WORKER NODE")

    from app.graph.nodes import financial_worker_node, FINANCIAL_WORKER_PROMPT
    from app.schemas.models import Task

    # Create a task
    task = Task(
        task_id="financial_1",
        agent_role="financial",
        instruction="获取TSLA的财务指标，包括市盈率、市值、收入增长",
        depends_on=[]
    )

    print_step(1, "Financial Worker Input", {
        "prompt": f"[System Prompt]\n{FINANCIAL_WORKER_PROMPT[:1500]}...\n\n[Task]\n{task.instruction}\n\nStep 1: Determine which MCP tools to call",
        "task": task.model_dump()
    })

    # Execute
    state = {"task": task}
    result = await financial_worker_node(state)

    # Show tool calls made
    task_result = result.get("task_results", {}).get("financial_1", {})

    print_step(2, "Financial Worker Output", {
        "structured_output": task_result,
        "state_changes": [
            f"Completed task: {task.task_id}",
            f"Extracted metrics for ticker: {task_result.get('ticker', 'unknown')}",
            f"Current price: {task_result.get('current_price')}",
            f"PE ratio: {task_result.get('pe_ratio')}",
            f"Market cap: {task_result.get('market_cap')}"
        ]
    })

    return result


async def test_research_worker():
    """Test Research Worker with full trace."""
    print_header("TEST 4: RESEARCH WORKER NODE")

    from app.graph.nodes import research_worker_node, RESEARCH_WORKER_PROMPT
    from app.schemas.models import Task

    task = Task(
        task_id="research_1",
        agent_role="research",
        instruction="获取TSLA的最新新闻和情绪分析",
        depends_on=[]
    )

    print_step(1, "Research Worker Input", {
        "prompt": f"[System Prompt]\n{RESEARCH_WORKER_PROMPT[:1500]}...\n\n[Task]\n{task.instruction}\n\nStep 1: Determine which MCP tools to call",
        "task": task.model_dump()
    })

    state = {"task": task}
    result = await research_worker_node(state)

    task_result = result.get("task_results", {}).get("research_1", {})

    print_step(2, "Research Worker Output", {
        "structured_output": task_result,
        "state_changes": [
            f"Completed task: {task.task_id}",
            f"Sentiment: {task_result.get('sentiment_label')} (score: {task_result.get('sentiment_score')})",
            f"Key themes: {task_result.get('key_themes', [])[:3]}",
            f"News count: {task_result.get('news_count')}"
        ]
    })

    return result


async def test_full_graph():
    """Test complete graph execution with full trace."""
    print_header("TEST 5: FULL GRAPH EXECUTION")

    from app.graph import get_graph

    graph = get_graph()

    user_query = "AAPL值得投资吗？分析财务状况和近期新闻"

    print_step(1, "Graph Input (Initial State)", {
        "prompt": f"User Query: {user_query}",
        "initial_state": {
            "user_query": user_query,
            "tickers": ["AAPL"],
            "plan": None,
            "task_results": {},
            "completed_tasks": [],
            "final_report": None
        }
    })

    print("\n>>> Starting Graph Execution...")
    print("=" * 80)

    start_time = time.time()

    # Execute graph
    initial_state = {
        "user_query": user_query,
        "tickers": ["AAPL"],
        "plan": None,
        "task_results": {},
        "completed_tasks": [],
        "final_report": None,
        "error_message": None,
    }

    result = await graph.ainvoke(initial_state)

    execution_time = time.time() - start_time

    print("=" * 80)
    print(f">>> Graph Execution Complete in {execution_time:.2f}s")

    # Show execution flow
    print_step(2, "Graph Execution Summary", {
        "state_changes": [
            f"Plan generated: {len(result.get('plan').tasks) if result.get('plan') else 0} tasks",
            f"Tasks completed: {len(result.get('completed_tasks', []))}",
            f"Task results collected: {list(result.get('task_results', {}).keys())}",
            f"Final report generated: {result.get('final_report') is not None}"
        ]
    })

    # Show final report
    if result.get("final_report"):
        report = result["final_report"]
        print_step(3, "Final Investment Report", {
            "structured_output": {
                "report_title": report.report_title,
                "executive_summary": report.executive_summary,
                "confidence_level": report.confidence_level,
                "financial_analysis": report.financial_analysis[:300] + "..." if len(report.financial_analysis) > 300 else report.financial_analysis,
                "sentiment_analysis": report.sentiment_analysis[:300] + "..." if len(report.sentiment_analysis) > 300 else report.sentiment_analysis,
                "risk_assessment": report.risk_assessment[:300] + "..." if len(report.risk_assessment) > 300 else report.risk_assessment,
                "conclusion": report.conclusion
            }
        })

    return result


async def run_all_tests():
    """Run all visual tests."""
    print()
    print("*" * 80)
    print("*" + " " * 30 + "LANGGRAPH VISUAL TEST" + " " * 27 + "*")
    print("*" * 80)

    try:
        # Test 1: MCP
        await test_mcp_detailed()
        await asyncio.sleep(1)

        # Test 2: Planner
        plan = await test_planner_node()
        await asyncio.sleep(1)

        # Test 3: Financial Worker
        await test_financial_worker()
        await asyncio.sleep(1)

        # Test 4: Research Worker
        await test_research_worker()
        await asyncio.sleep(1)

        # Test 5: Full Graph
        await test_full_graph()

        # Summary
        print_header("TEST COMPLETE")
        print("All tests completed successfully!")
        print()

    except Exception as e:
        print(f"\n[X] Test Failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(run_all_tests())
