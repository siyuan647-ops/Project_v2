"""Traced Investment Advisor agent."""

from app.agents.llm_config import get_model_client
from app.prompts.investment_advisor import INVESTMENT_ADVISOR_SYSTEM_MESSAGE as SYSTEM_MESSAGE
from debug.agents.traced_base import TracedAssistantAgent


def create_traced_investment_advisor() -> TracedAssistantAgent:
    """Create Investment Advisor agent with tracing enabled."""
    return TracedAssistantAgent(
        name="Investment_Advisor",
        system_message=SYSTEM_MESSAGE,
        model_client=get_model_client(),
    )
