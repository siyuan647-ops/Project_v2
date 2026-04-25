"""Traced Supervisor V2 - Dynamic Execution with Full Tracing."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.agents.planner_v2 import PlannerOutput, ExecutionStep, RoutingMode
from app.agents.financial_analyst import create_financial_analyst
from app.agents.research_analyst import create_research_analyst
from app.agents.investment_advisor import create_investment_advisor
from debug.agents.traced_financial import create_traced_financial_analyst
from debug.agents.traced_research import create_traced_research_analyst
from debug.agents.traced_advisor import create_traced_investment_advisor
from autogen_agentchat.messages import TextMessage

logger = logging.getLogger(__name__)


@dataclass
class TracedStepResult:
    """Result of executing a single step with full trace."""
    step_id: int
    agent: str
    tool: str
    status: str
    output: str
    execution_time_ms: float
    input_task: str
    error: str | None = None
    agent_trace: dict | None = None


@dataclass
class TracedSupervisorResult:
    """Result with full execution traces."""
    answer: str
    planner_output: PlannerOutput
    step_results: list[TracedStepResult]
    execution_time_ms: float
    replan_count: int
    execution_flow: list[dict]
    agent_traces: list[dict]


class TracedSupervisorV2:
    """Supervisor with full execution tracing."""

    def __init__(self):
        self.agent_creators = {
            "Financial_Analyst": create_traced_financial_analyst,
            "Research_Analyst": create_traced_research_analyst,
            "Investment_Advisor": create_traced_investment_advisor,
        }

    async def execute_plan(
        self,
        plan: PlannerOutput,
        execution_flow: list | None = None,
        agent_traces: list | None = None
    ) -> TracedSupervisorResult:
        """Execute plan with full tracing."""
        start_time = time.time()
        step_results: list[TracedStepResult] = []
        execution_flow = execution_flow or []
        agent_traces = agent_traces or []
        replan_count = 0

        execution_plan = plan.execution_plan
        if not execution_plan or not execution_plan.steps:
            answer = await self._execute_simple(plan, execution_flow, agent_traces)
            return TracedSupervisorResult(
                answer=answer,
                planner_output=plan,
                step_results=step_results,
                execution_time_ms=(time.time() - start_time) * 1000,
                replan_count=replan_count,
                execution_flow=execution_flow,
                agent_traces=agent_traces,
            )

        steps = execution_plan.steps
        logger.info(f"[TracedSupervisor] Starting execution of {len(steps)} steps")
        execution_flow.append({
            "step": "init",
            "action": "execution_start",
            "total_steps": len(steps)
        })

        pending_steps = {s.step_id: s for s in steps}
        completed_steps: dict[int, TracedStepResult] = {}
        failed_steps: dict[int, TracedStepResult] = {}

        while pending_steps:
            ready_steps = self._get_ready_steps(
                pending_steps, completed_steps, failed_steps
            )

            if not ready_steps:
                logger.error(f"[TracedSupervisor] Deadlock: {list(pending_steps.keys())}")
                execution_flow.append({
                    "step": "error",
                    "action": "deadlock",
                    "pending": list(pending_steps.keys())
                })
                break

            for step in ready_steps:
                execution_flow.append({
                    "step": step.step_id,
                    "agent": step.agent,
                    "action": "start",
                    "tool": step.tool
                })

                result = await self._execute_step(
                    step, plan, completed_steps, execution_flow, agent_traces
                )
                step_results.append(result)

                if result.status == "success":
                    completed_steps[step.step_id] = result
                else:
                    failed_steps[step.step_id] = result

                del pending_steps[step.step_id]

        answer = await self._generate_answer(plan, completed_steps, step_results)
        execution_time = (time.time() - start_time) * 1000

        execution_flow.append({
            "step": "complete",
            "action": "execution_end",
            "time_ms": execution_time,
            "steps_completed": len(completed_steps),
            "steps_failed": len(failed_steps)
        })

        return TracedSupervisorResult(
            answer=answer,
            planner_output=plan,
            step_results=step_results,
            execution_time_ms=execution_time,
            replan_count=replan_count,
            execution_flow=execution_flow,
            agent_traces=agent_traces,
        )

    def _get_ready_steps(
        self,
        pending_steps: dict[int, ExecutionStep],
        completed_steps: dict[int, TracedStepResult],
        failed_steps: dict[int, TracedStepResult],
    ) -> list[ExecutionStep]:
        """Get steps ready to execute."""
        ready = []
        for step_id, step in pending_steps.items():
            if not step.depends_on:
                ready.append(step)
            else:
                deps_satisfied = all(
                    dep_id in completed_steps for dep_id in step.depends_on
                )
                if deps_satisfied:
                    ready.append(step)
        return ready

    async def _execute_step(
        self,
        step: ExecutionStep,
        plan: PlannerOutput,
        completed_steps: dict[int, TracedStepResult],
        execution_flow: list,
        agent_traces: list,
    ) -> TracedStepResult:
        """Execute a single step with tracing."""
        step_start = time.time()
        logger.info(f"[TracedSupervisor] Step {step.step_id}: {step.description}")

        agent_creator = self.agent_creators.get(step.agent)
        if not agent_creator:
            error_msg = f"Unknown agent: {step.agent}"
            execution_flow.append({
                "step": step.step_id,
                "action": "error",
                "error": error_msg
            })
            return TracedStepResult(
                step_id=step.step_id,
                agent=step.agent,
                tool=step.tool,
                status="failed",
                output="",
                execution_time_ms=(time.time() - step_start) * 1000,
                input_task="",
                error=error_msg,
            )

        agent = agent_creator()
        task = self._build_task(step, plan, completed_steps)

        try:
            response = await agent.on_messages(
                [TextMessage(content=task, source="Supervisor")],
                cancellation_token=None
            )
            output = response.chat_message.content

            # Capture trace if available
            agent_trace = None
            if hasattr(agent, 'get_last_trace'):
                agent_trace = agent.get_last_trace()
                if agent_trace:
                    agent_traces.append(agent_trace)

            execution_time = (time.time() - step_start) * 1000

            execution_flow.append({
                "step": step.step_id,
                "agent": step.agent,
                "action": "complete",
                "output_length": len(output),
                "time_ms": execution_time
            })

            return TracedStepResult(
                step_id=step.step_id,
                agent=step.agent,
                tool=step.tool,
                status="success",
                output=output,
                execution_time_ms=execution_time,
                input_task=task,
                agent_trace=agent_trace,
            )

        except Exception as e:
            logger.exception(f"[TracedSupervisor] Step {step.step_id} failed")
            execution_flow.append({
                "step": step.step_id,
                "agent": step.agent,
                "action": "error",
                "error": str(e)
            })
            return TracedStepResult(
                step_id=step.step_id,
                agent=step.agent,
                tool=step.tool,
                status="failed",
                output="",
                execution_time_ms=(time.time() - step_start) * 1000,
                input_task=task,
                error=str(e),
            )

    def _build_task(
        self,
        step: ExecutionStep,
        plan: PlannerOutput,
        completed_steps: dict[int, TracedStepResult],
    ) -> str:
        """Build task with dependency context."""
        context_parts = []
        for dep_id in step.depends_on:
            if dep_id in completed_steps:
                dep_result = completed_steps[dep_id]
                context_parts.append(
                    f"## Previous Step {dep_id} ({dep_result.agent}):\n"
                    f"{dep_result.output[:500]}..."
                )

        context = "\n\n".join(context_parts)

        task = f"""## Task Description
{step.description}

## Tool to Use
{step.tool}

## Parameters
{step.params}

## Original User Question
{plan.user_question}
"""

        if context:
            task += f"\n## Context from Previous Steps\n{context}\n"

        task += "\nPlease execute this task and provide your analysis results."
        return task

    async def _generate_answer(
        self,
        plan: PlannerOutput,
        completed_steps: dict[int, TracedStepResult],
        step_results: list[TracedStepResult],
    ) -> str:
        """Generate final answer."""
        advisor_steps = [
            s for s in plan.execution_plan.steps
            if s.agent == "Investment_Advisor" and s.step_id in completed_steps
        ]

        if advisor_steps:
            last_advisor = advisor_steps[-1]
            return completed_steps[last_advisor.step_id].output

        outputs = []
        for result in step_results:
            if result.status == "success":
                outputs.append(f"### {result.agent} (Step {result.step_id})\n{result.output}")

        if not outputs:
            return "执行失败，没有获得有效结果。"

        return "\n\n".join(outputs)

    async def _execute_simple(
        self,
        plan: PlannerOutput,
        execution_flow: list,
        agent_traces: list
    ) -> str:
        """Fallback execution when no execution plan."""
        logger.warning("[TracedSupervisor] No execution plan, using fallback")
        execution_flow.append({"step": "fallback", "action": "simple_execution"})

        research_target = plan.extracted_entities.get("research_target", "")

        if plan.routing_mode == RoutingMode.REJECT:
            return self._handle_reject_mode(plan)

        # Simple fallback using new task format
        if plan.routing_mode == RoutingMode.QUANTITATIVE:
            agent = create_traced_financial_analyst()
            task = f"""## Task Description
分析 {research_target or '指定对象'} 的财务数据

## Tool to Use
get_stock_info / get_financial_statements

## Parameters
根据问题获取相关财务数据

## Original User Question
{plan.user_question}

请执行分析并提供结果。"""
        elif plan.routing_mode == RoutingMode.QUALITATIVE:
            agent = create_traced_research_analyst()
            task = f"""## Task Description
研究 {research_target or '相关主题'} 的最新动态

## Tool to Use
search_company_news

## Parameters
根据主题构建搜索关键词

## Original User Question
{plan.user_question}

请执行研究并提供结果。"""
        else:
            # Comprehensive - parallel execution
            fin = create_traced_financial_analyst()
            res = create_traced_research_analyst()

            fin_task = f"""## Task Description
分析 {research_target or '指定对象'} 的财务数据

## Tool to Use
get_stock_info / get_financial_statements

## Original User Question
{plan.user_question}"""

            res_task = f"""## Task Description
研究 {research_target or '相关主题'} 的最新动态

## Tool to Use
search_company_news

## Original User Question
{plan.user_question}"""

            fin_future = fin.on_messages(
                [TextMessage(content=fin_task, source="Supervisor")],
                cancellation_token=None
            )
            res_future = res.on_messages(
                [TextMessage(content=res_task, source="Supervisor")],
                cancellation_token=None
            )

            fin_resp, res_resp = await asyncio.gather(fin_future, res_future)

            # Capture traces
            for a in [fin, res]:
                if hasattr(a, 'get_last_trace'):
                    trace = a.get_last_trace()
                    if trace:
                        agent_traces.append(trace)

            return f"Financial:\n{fin_resp.chat_message.content}\n\nResearch:\n{res_resp.chat_message.content}"

        response = await agent.on_messages(
            [TextMessage(content=task, source="Supervisor")],
            cancellation_token=None
        )

        if hasattr(agent, 'get_last_trace'):
            trace = agent.get_last_trace()
            if trace:
                agent_traces.append(trace)

        return response.chat_message.content

    def _handle_reject_mode(self, plan: PlannerOutput) -> str:
        """Handle reject mode."""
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


# Global instance
traced_supervisor = TracedSupervisorV2()


async def execute_with_traced_supervisor(
    plan: PlannerOutput,
    execution_flow: list | None = None,
    agent_traces: list | None = None
) -> TracedSupervisorResult:
    """Convenience function."""
    return await traced_supervisor.execute_plan(plan, execution_flow, agent_traces)
