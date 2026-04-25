"""Traced Financial Analyst agent."""

from app.agents.llm_config import get_model_client
from app.tools.stock_data import get_financial_statements, get_price_history
from app.prompts.financial_analyst import FINANCIAL_ANALYST_SYSTEM_MESSAGE as SYSTEM_MESSAGE
from debug.agents.traced_base import TracedAssistantAgent


def create_traced_financial_analyst() -> TracedAssistantAgent:
    """Create Financial Analyst agent with tracing enabled."""
    return TracedAssistantAgent(
        name="Financial_Analyst",
        system_message=SYSTEM_MESSAGE,
        model_client=get_model_client(),
        tools=[get_financial_statements, get_price_history],
    )
