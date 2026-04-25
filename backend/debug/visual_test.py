"""Visual test runner for LangGraph with full step-by-step output."""

import asyncio
import json
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

sys.path.insert(0, 'd:/project2/backend')

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from rich.syntax import Syntax
from rich import box

console = Console()


class VisualTestRunner:
    """Run tests with full visual output of each step."""

    def __init__(self):
        self.trace_data = []
        self.current_step = 0

    def print_header(self, title: str):
        """Print section header."""
        console.print()
        console.print(Panel(
            f"[bold cyan]{title}[/bold cyan]",
            box=box.DOUBLE,
            padding=(1, 2)
        ))

    def print_step(self, step_num: int, title: str, content: Dict[str, Any]):
        """Print a step with formatted content."""
        self.current_step = step_num

        # Step header
        console.print()
        console.print(f"[bold green]Step {step_num}: {title}[/bold green]")
        console.print("─" * 80)

        # Print each field
        for key, value in content.items():
            if key == "prompt" and value:
                console.print(f"\n[bold yellow]📥 {key.upper()}:[/bold yellow]")
                console.print(Syntax(value, "markdown", theme="monokai", line_numbers=True))

            elif key == "response" and value:
                console.print(f"\n[bold green]📤 {key.upper()}:[/bold green]")
                if isinstance(value, str) and len(value) > 500:
                    console.print(Syntax(value[:500] + "...", "json", theme="monokai"))
                else:
                    console.print(Syntax(json.dumps(value, indent=2, ensure_ascii=False), "json", theme="monokai"))

            elif key == "tools_called" and value:
                console.print(f"\n[bold blue]🔧 TOOLS CALLED:[/bold blue]")
                for tool in value:
                    console.print(f"  • {tool['name']}: {json.dumps(tool['args'], ensure_ascii=False)}")
                    if 'result' in tool:
                        result_preview = str(tool['result'])[:200]
                        console.print(f"    → {result_preview}...")

            elif key == "structured_output" and value:
                console.print(f"\n[bold magenta]📊 STRUCTURED OUTPUT:[/bold magenta]")
                console.print(Syntax(json.dumps(value, indent=2, ensure_ascii=False, default=str), "json", theme="monokai"))

            elif key == "state_changes" and value:
                console.print(f"\n[bold cyan]📝 STATE CHANGES:[/bold cyan]")
                for change in value:
                    console.print(f"  • {change}")

            elif value:
                console.print(f"\n[bold]{key}:[/bold] {value}")

        console.print("─" * 80)

    async def test_mcp_detailed(self):
        """Test MCP with detailed output."""
        self.print_header("TEST 1: MCP SERVER CONNECTION & TOOL CALLS")

        from app.mcp_client import get_mcp_client

        client = get_mcp_client()

        # Step 1: List tools
        console.print("\n[bold]Step 1.1: Listing available tools...[/bold]")
        tools = await client.list_tools()

        table = Table(title="Available MCP Tools", box=box.ROUNDED)
        table.add_column("Tool Name", style="cyan")
        table.add_column("Description", style="green")
        table.add_column("Parameters", style="yellow")

        for tool in tools:
            params = json.dumps(tool.get('parameters', {}), ensure_ascii=False)[:50]
            table.add_row(
                tool['name'],
                tool['description'][:60],
                params + "..."
            )
        console.print(table)

        # Step 2: Call get_stock_info
        self.print_step(1, "MCP Tool Call - get_stock_info", {
            "prompt": "Call get_stock_info with ticker='AAPL'",
            "tools_called": [{"name": "get_stock_info", "args": {"ticker": "AAPL"}}]
        })

        result = await client.get_stock_info("AAPL")

        self.print_step(2, "MCP Tool Response", {
            "response": result,
            "state_changes": [f"Received stock data for AAPL", f"Close price: {result.get('close_price')}"]
        })

        # Step 3: Call get_ticker_news
        self.print_step(3, "MCP Tool Call - get_ticker_news", {
            "prompt": "Call get_ticker_news with ticker='AAPL', limit=3",
            "tools_called": [{"name": "get_ticker_news", "args": {"ticker": "AAPL", "limit": 3}}]
        })

        news = await client.get_ticker_news("AAPL", limit=3)

        self.print_step(4, "MCP Tool Response", {
            "response": {"news_count": len(news), "articles": news[:2] if news else []},
            "state_changes": [f"Received {len(news)} news articles"]
        })

        return True

    async def test_planner_node(self):
        """Test Planner Node with full visibility."""
        self.print_header("TEST 2: PLANNER NODE - TASK DECOMPOSITION")

        from app.graph.nodes import planner_node
        from langchain_core.messages import HumanMessage, SystemMessage
        from app.config import settings
        from langchain_openai import ChatOpenAI

        # Show the prompt
        from app.graph.nodes import PLANNER_SYSTEM_PROMPT

        user_query = "比较TSLA和电动车行业其他公司的估值"

        self.print_step(1, "Planner Input", {
            "prompt": f"[System]\n{PLANNER_SYSTEM_PROMPT}\n\n[User]\nCreate a task plan for: {user_query}",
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
                    "instruction": task.instruction[:80] + "..." if len(task.instruction) > 80 else task.instruction,
                    "depends_on": task.depends_on
                })

        self.print_step(2, "Planner Output (Structured)", {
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
        console.print("\n[bold cyan]📋 Execution Plan (DAG):[/bold cyan]")
        if plan and plan.tasks:
            tree = Tree("[bold]Plan Root[/bold]")
            task_nodes = {}

            # Create nodes
            for task in plan.tasks:
                node_label = f"[{task.agent_role}] {task.task_id}"
                if not task.depends_on:
                    task_nodes[task.task_id] = tree.add(f"[green]{node_label}[/green]")
                else:
                    # Find parent
                    for dep in task.depends_on:
                        if dep in task_nodes:
                            task_nodes[task.task_id] = task_nodes[dep].add(f"[yellow]{node_label}[/yellow]")
                            break

            console.print(tree)

        return plan

    async def test_financial_worker(self):
        """Test Financial Worker with full trace."""
        self.print_header("TEST 3: FINANCIAL WORKER NODE")

        from app.graph.nodes import financial_worker_node
        from app.schemas.models import Task

        # Create a task
        task = Task(
            task_id="financial_1",
            agent_role="financial",
            instruction="获取TSLA的财务指标，包括市盈率、市值、收入增长",
            depends_on=[]
        )

        self.print_step(1, "Financial Worker Input", {
            "prompt": f"Task: {task.instruction}\n\nStep 1: Determine which MCP tools to call",
            "task": task.model_dump()
        })

        # Execute
        state = {"task": task}
        result = await financial_worker_node(state)

        # Show tool calls made
        task_result = result.get("task_results", {}).get("financial_1", {})

        self.print_step(2, "Financial Worker Output", {
            "structured_output": task_result,
            "state_changes": [
                f"Completed task: {task.task_id}",
                f"Extracted metrics for ticker: {task_result.get('ticker', 'unknown')}",
                f"Current price: {task_result.get('current_price')}",
                f"PE ratio: {task_result.get('pe_ratio')}"
            ]
        })

        return result

    async def test_research_worker(self):
        """Test Research Worker with full trace."""
        self.print_header("TEST 4: RESEARCH WORKER NODE")

        from app.graph.nodes import research_worker_node
        from app.schemas.models import Task

        task = Task(
            task_id="research_1",
            agent_role="research",
            instruction="获取TSLA的最新新闻和情绪分析",
            depends_on=[]
        )

        self.print_step(1, "Research Worker Input", {
            "prompt": f"Task: {task.instruction}\n\nStep 1: Determine which MCP tools to call",
            "task": task.model_dump()
        })

        state = {"task": task}
        result = await research_worker_node(state)

        task_result = result.get("task_results", {}).get("research_1", {})

        self.print_step(2, "Research Worker Output", {
            "structured_output": task_result,
            "state_changes": [
                f"Completed task: {task.task_id}",
                f"Sentiment: {task_result.get('sentiment_label')} ({task_result.get('sentiment_score')})",
                f"Key themes: {task_result.get('key_themes', [])[:3]}"
            ]
        })

        return result

    async def test_full_graph(self):
        """Test complete graph execution with full trace."""
        self.print_header("TEST 5: FULL GRAPH EXECUTION")

        from app.graph import get_graph

        graph = get_graph()

        user_query = "AAPL值得投资吗？分析财务状况和近期新闻"

        self.print_step(1, "Graph Input (Initial State)", {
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

        console.print("\n[bold yellow]🚀 Starting Graph Execution...[/bold yellow]")
        console.print("=" * 80)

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

        console.print("=" * 80)
        console.print(f"[bold green]✅ Graph Execution Complete in {execution_time:.2f}s[/bold green]")

        # Show execution flow
        self.print_step(2, "Graph Execution Summary", {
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
            self.print_step(3, "Final Investment Report", {
                "structured_output": {
                    "report_title": report.report_title,
                    "executive_summary": report.executive_summary,
                    "confidence_level": report.confidence_level,
                    "financial_analysis": report.financial_analysis[:200] + "..." if len(report.financial_analysis) > 200 else report.financial_analysis,
                    "sentiment_analysis": report.sentiment_analysis[:200] + "..." if len(report.sentiment_analysis) > 200 else report.sentiment_analysis,
                    "conclusion": report.conclusion
                }
            })

        return result

    async def run_all_tests(self):
        """Run all visual tests."""
        console.print(Panel(
            "[bold white on blue] LANGGRAPH MULTI-AGENT VISUAL TEST [/bold white on blue]",
            box=box.DOUBLE,
            padding=(2, 4)
        ))

        try:
            # Test 1: MCP
            await self.test_mcp_detailed()
            await asyncio.sleep(1)

            # Test 2: Planner
            plan = await self.test_planner_node()
            await asyncio.sleep(1)

            # Test 3: Financial Worker
            await self.test_financial_worker()
            await asyncio.sleep(1)

            # Test 4: Research Worker
            await self.test_research_worker()
            await asyncio.sleep(1)

            # Test 5: Full Graph
            await self.test_full_graph()

            # Summary
            self.print_header("TEST COMPLETE")
            console.print("[bold green]All tests completed successfully![/bold green]")

        except Exception as e:
            console.print(f"\n[bold red]❌ Test Failed: {e}[/bold red]")
            import traceback
            console.print(Syntax(traceback.format_exc(), "python", theme="monokai"))


if __name__ == "__main__":
    runner = VisualTestRunner()
    asyncio.run(runner.run_all_tests())
