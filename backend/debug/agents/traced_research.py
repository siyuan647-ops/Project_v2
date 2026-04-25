"""Traced Research Analyst agent."""

from app.agents.llm_config import get_model_client
from app.tools.news_search import search_company_news
from app.prompts.research_analyst_v2 import RESEARCH_ANALYST_SYSTEM_MESSAGE as SYSTEM_MESSAGE
from debug.agents.traced_base import TracedAssistantAgent


def create_traced_research_analyst() -> TracedAssistantAgent:
    """Create Research Analyst agent with tracing enabled."""
    return TracedAssistantAgent(
        name="Research_Analyst",
        system_message=SYSTEM_MESSAGE,
        model_client=get_model_client(),
        tools=[search_company_news],
    )
