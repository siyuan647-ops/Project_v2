"""Traced orchestrator with full execution visibility."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from autogen_agentchat.messages import TextMessage

from app.agents.planner_v2 import PlannerOutput, RoutingMode
from debug.agents.traced_planner import run_traced_planner
from debug.agents.traced_financial import create_traced_financial_analyst
from debug.agents.traced_research import create_traced_research_analyst
from debug.agents.traced_advisor import create_traced_investment_advisor


@dataclass
class TracedOrchestratorResult:
    """Result with full execution traces."""
    answer: str
    planner_output: PlannerOutput
    intermediate_outputs: dict[str, Any]
    execution_time_ms: float
    agent_traces: list[dict] = field(default_factory=list)
    execution_flow: list[dict] = field(default_factory=list)


async def traced_orchestrate(user_question: str) -> TracedOrchestratorResult:
    """Execute with full tracing of all agent interactions."""
    start_time = time.time()
    execution_flow = []
    agent_traces = []

    # Step 1: Planner
    execution_flow.append({"step": 1, "agent": "Planner", "action": "analyzing_intent"})
    plan = await run_traced_planner(user_question, agent_traces)
    execution_flow.append({
        "step": 1,
        "agent": "Planner",
        "action": "complete",
        "decision": {
            "intent": plan.intent,
            "mode": plan.routing_mode.value,
            "target_agents": plan.target_agents,
            "entities": plan.extracted_entities
        }
    })

    tickers = plan.extracted_entities.get("tickers", [])
    intermediate_outputs = {}

    # Execute based on routing mode
    if plan.routing_mode == RoutingMode.REJECT:
        answer = _handle_reject_mode(plan)

    elif plan.routing_mode == RoutingMode.QUANTITATIVE:
        answer = await _execute_mode_a_traced(
            plan, tickers, intermediate_outputs, execution_flow, agent_traces
        )

    elif plan.routing_mode == RoutingMode.QUALITATIVE:
        answer = await _execute_mode_b_traced(
            plan, tickers, intermediate_outputs, execution_flow, agent_traces
        )

    elif plan.routing_mode == RoutingMode.COMPREHENSIVE:
        answer = await _execute_mode_c_traced(
            plan, tickers, intermediate_outputs, execution_flow, agent_traces
        )

    else:
        answer = "系统错误：未知的路由模式"

    execution_time = (time.time() - start_time) * 1000

    return TracedOrchestratorResult(
        answer=answer,
        planner_output=plan,
        intermediate_outputs=intermediate_outputs,
        execution_time_ms=execution_time,
        agent_traces=agent_traces,
        execution_flow=execution_flow
    )


async def _execute_mode_a_traced(
    plan: PlannerOutput,
    tickers: list[str],
    outputs: dict,
    execution_flow: list,
    agent_traces: list
) -> str:
    """Mode A: Quantitative with tracing."""
    if not tickers:
        return "请提供具体的股票代码或公司名称。"

    is_comparison = len(tickers) > 1
    target_desc = f"对比股票：{', '.join(tickers)}" if is_comparison else f"目标股票：{tickers[0]}"

    # Step A1: Financial Analyst
    execution_flow.append({"step": 2, "agent": "Financial_Analyst", "action": "fetching_data"})

    financial = create_traced_financial_analyst()

    # Check if plan has execution_plan (new format)
    execution_plan = getattr(plan, 'execution_plan', None)
    if execution_plan and hasattr(execution_plan, 'steps') and execution_plan.steps:
        # New format: pass execution_plan to agent
        steps_desc = "\n".join([
            f"Step {s.step_id}: {s.description} (Tool: {s.tool}, Params: {s.params})"
            for s in execution_plan.steps
        ])
        financial_task = f"""请严格按照以下执行计划完成财务分析任务。

## 执行计划
{steps_desc}

## 原始问题
{plan.user_question}

请按步骤顺序执行，每个步骤使用正确的工具获取数据，最后生成完整的财务分析报告。"""
    else:
        # Legacy format: use old task description
        financial_task = f"""根据以下Planner的指令，获取并分析财务数据。

Planner指令：
- 意图：{plan.intent}
- 需要的数据：{plan.extracted_entities.get('metrics', [])}
- 时间范围：{plan.extracted_entities.get('time_period', '最新')}
- 是否对比：{"是" if is_comparison else "否"}

{target_desc}
原始问题：{plan.user_question}

{"请获取这些股票的财务数据并进行对比分析。" if is_comparison else "请获取相关财务数据并生成数据摘要。"}"""

    financial_response = await financial.on_messages(
        [TextMessage(content=financial_task, source="Planner")],
        cancellation_token=None
    )

    # Capture trace
    trace = financial.get_last_trace()
    if trace:
        agent_traces.append(trace)

    financial_summary = financial_response.chat_message.content
    outputs["financial_summary"] = financial_summary

    execution_flow.append({
        "step": 2,
        "agent": "Financial_Analyst",
        "action": "complete",
        "output_length": len(financial_summary)
    })

    # Step A2: Investment Advisor
    execution_flow.append({"step": 3, "agent": "Investment_Advisor", "action": "packaging_response"})

    advisor = create_traced_investment_advisor()

    advisor_task = f"""作为投资撰写顾问，请将以下财务数据摘要包装为专业、温和的回答。

原始用户问题：{plan.user_question}

财务数据摘要：
{financial_summary}

要求：
1. 直接回答用户的问题
2. 使用专业但易懂的语言
3. 添加适当的风险提示
4. 保持客观，不给出绝对的买入/卖出建议"""

    advisor_response = await advisor.on_messages(
        [TextMessage(content=advisor_task, source="Financial_Analyst")],
        cancellation_token=None
    )

    # Capture trace
    trace = advisor.get_last_trace()
    if trace:
        agent_traces.append(trace)

    execution_flow.append({
        "step": 3,
        "agent": "Investment_Advisor",
        "action": "complete"
    })

    return advisor_response.chat_message.content


async def _execute_mode_b_traced(
    plan: PlannerOutput,
    tickers: list[str],
    outputs: dict,
    execution_flow: list,
    agent_traces: list
) -> str:
    """Mode B: Qualitative with tracing."""
    is_comparison = len(tickers) > 1

    if is_comparison and len(tickers) >= 2:
        research_target = ", ".join(tickers)
    elif tickers:
        research_target = tickers[0]
    else:
        research_target = plan.intent or plan.user_question[:30]

    # Step B1: Research Analyst
    execution_flow.append({"step": 2, "agent": "Research_Analyst", "action": "researching"})

    research = create_traced_research_analyst()

    # Check if plan has execution_plan (new format)
    execution_plan = getattr(plan, 'execution_plan', None)
    if execution_plan and hasattr(execution_plan, 'steps') and execution_plan.steps:
        # New format: pass execution_plan to agent
        steps_desc = "\n".join([
            f"Step {s.step_id}: {s.description} (Tool: {s.tool}, Params: {s.params})"
            for s in execution_plan.steps if s.agent == "Research_Analyst"
        ])
        if steps_desc:
            research_task = f"""请严格按照以下执行计划完成研究分析任务。

## 执行计划
{steps_desc}

## 原始问题
{plan.user_question}

请按步骤顺序执行，每个步骤使用正确的工具获取数据，最后生成完整的研究分析报告。"""
        else:
            # No Research_Analyst steps in plan, use legacy
            research_task = f"""执行研究分析任务。

## 分析目标
{research_target}

## 用户问题
{plan.user_question}

请收集相关信息并生成研究报告。"""
    else:
        # Legacy format: use old task description
        research_task = f"""执行研究分析任务。

## 分析目标
{research_target}

## 用户问题
{plan.user_question}

请收集相关信息并生成研究报告。"""

    research_response = await research.on_messages(
        [TextMessage(content=research_task, source="Planner")],
        cancellation_token=None
    )

    trace = research.get_last_trace()
    if trace:
        agent_traces.append(trace)

    research_draft = research_response.chat_message.content
    outputs["research_draft"] = research_draft

    execution_flow.append({
        "step": 2,
        "agent": "Research_Analyst",
        "action": "complete",
        "output_length": len(research_draft)
    })

    # Step B2: Investment Advisor
    execution_flow.append({"step": 3, "agent": "Investment_Advisor", "action": "refining"})

    advisor = create_traced_investment_advisor()

    advisor_task = f"""作为投资撰写顾问，请对以下研报草稿进行梳理和完善。

原始用户问题：{plan.user_question}

研报草稿：
{research_draft}

要求：
1. 逻辑清晰地组织信息
2. 添加适当的风险提示
3. 区分事实和观点
4. 不给出具体的投资操作建议"""

    advisor_response = await advisor.on_messages(
        [TextMessage(content=advisor_task, source="Research_Analyst")],
        cancellation_token=None
    )

    trace = advisor.get_last_trace()
    if trace:
        agent_traces.append(trace)

    execution_flow.append({"step": 3, "agent": "Investment_Advisor", "action": "complete"})

    return advisor_response.chat_message.content


async def _execute_mode_c_traced(
    plan: PlannerOutput,
    tickers: list[str],
    outputs: dict,
    execution_flow: list,
    agent_traces: list
) -> str:
    """Mode C: Comprehensive with tracing."""
    if not tickers:
        return "请提供具体的股票代码或公司名称。"

    is_comparison = len(tickers) > 1
    ticker_desc = ', '.join(tickers) if len(tickers) <= 3 else f"{tickers[0]}等{len(tickers)}只股票"

    # Step C1: Parallel execution
    execution_flow.append({"step": 2, "agent": "Financial+Research", "action": "parallel_execution"})

    financial = create_traced_financial_analyst()
    research = create_traced_research_analyst()

    # Check if plan has execution_plan (new format)
    execution_plan = getattr(plan, 'execution_plan', None)
    if execution_plan and hasattr(execution_plan, 'steps') and execution_plan.steps:
        # New format: filter steps by agent type
        financial_steps = "\n".join([
            f"Step {s.step_id}: {s.description} (Tool: {s.tool}, Params: {s.params})"
            for s in execution_plan.steps if s.agent == "Financial_Analyst"
        ])
        research_steps = "\n".join([
            f"Step {s.step_id}: {s.description} (Tool: {s.tool}, Params: {s.params})"
            for s in execution_plan.steps if s.agent == "Research_Analyst"
        ])

        if financial_steps:
            financial_task = f"""请严格按照以下执行计划完成财务分析任务。

## 执行计划
{financial_steps}

## 原始问题
{plan.user_question}

请按步骤顺序执行，每个步骤使用正确的工具获取数据，最后生成完整的财务分析报告。"""
        else:
            financial_task = f"""全面财务分析任务。

目标股票：{ticker_desc}
用户问题：{plan.user_question}

请获取关键财务指标并生成财务分析报告。"""

        if research_steps:
            research_task = f"""请严格按照以下执行计划完成研究分析任务。

## 执行计划
{research_steps}

## 原始问题
{plan.user_question}

请按步骤顺序执行，每个步骤使用正确的工具获取数据，最后生成完整的研究分析报告。"""
        else:
            research_task = f"""全面研究分析任务。

目标股票：{ticker_desc}
用户问题：{plan.user_question}

请收集公司概况、行业动态、竞争格局、近期新闻等信息并生成研究报告。"""
    else:
        # Legacy format: use old task description
        financial_task = f"""全面财务分析任务。

目标股票：{ticker_desc}
用户问题：{plan.user_question}

请获取关键财务指标并生成财务分析报告。"""

        research_task = f"""全面研究分析任务。

目标股票：{ticker_desc}
用户问题：{plan.user_question}

请收集公司概况、行业动态、竞争格局、近期新闻等信息并生成研究报告。"""

    # Execute in parallel
    financial_future = financial.on_messages(
        [TextMessage(content=financial_task, source="Planner")],
        cancellation_token=None
    )
    research_future = research.on_messages(
        [TextMessage(content=research_task, source="Planner")],
        cancellation_token=None
    )

    financial_response, research_response = await asyncio.gather(
        financial_future, research_future
    )

    # Capture traces
    fin_trace = financial.get_last_trace()
    res_trace = research.get_last_trace()
    if fin_trace:
        agent_traces.append(fin_trace)
    if res_trace:
        agent_traces.append(res_trace)

    financial_report = financial_response.chat_message.content
    research_report = research_response.chat_message.content

    outputs["financial_report"] = financial_report
    outputs["research_report"] = research_report

    execution_flow.append({
        "step": 2,
        "agent": "Financial+Research",
        "action": "complete",
        "financial_length": len(financial_report),
        "research_length": len(research_report)
    })

    # Step C2: Investment Advisor synthesis
    execution_flow.append({"step": 3, "agent": "Investment_Advisor", "action": "synthesizing"})

    advisor = create_traced_investment_advisor()

    advisor_task = f"""作为投资撰写顾问，请综合以下两份报告，撰写完整的投资价值评估。

原始用户问题：{plan.user_question}
目标股票：{ticker_desc}

--- 财务分析报告 ---
{financial_report}

--- 研究报告 ---
{research_report}

综合要求：
1. 整合财务数据定性分析
2. 识别可能的冲突并解释
3. 给出全面的投资视角
4. 必须包含风险提示和免责声明
5. 不给出绝对的买入/卖出建议"""

    advisor_response = await advisor.on_messages(
        [TextMessage(content=advisor_task, source="Synthesis")],
        cancellation_token=None
    )

    trace = advisor.get_last_trace()
    if trace:
        agent_traces.append(trace)

    execution_flow.append({"step": 3, "agent": "Investment_Advisor", "action": "complete"})

    return advisor_response.chat_message.content


def _handle_reject_mode(plan: PlannerOutput) -> str:
    """Handle Mode D: Rejection."""
    safety = plan.safety_check or {}
    rejection_reason = safety.get("rejection_reason", "off_topic")

    if rejection_reason == "dangerous":
        return ("抱歉，我无法回答涉及市场操纵、内幕交易或其他违规操作的问题。"
                "如果您有关于合规投资分析的疑问，我很乐意帮助。")
    elif rejection_reason == "prompt_injection":
        return ("检测到异常输入模式。请用自然语言提出您的投资分析问题，"
                "例如：'分析一下苹果公司的财务状况'")
    else:
        return ("抱歉，我是一个专注于股票投资分析的AI助手。"
                "我可以帮您分析具体股票的财务状况、行业动态或投资价值。\n\n"
                "例如：\n"
                "• 'AAPL的市盈率是多少？'\n"
                "• '特斯拉最近有什么重大新闻？'\n"
                "• '分析一下英伟达的投资价值'")
