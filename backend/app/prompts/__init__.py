"""Industrial-grade prompts for all agents.

This module contains production-ready system messages and prompt templates
following industry best practices for LLM-based applications.
"""

from .investment_advisor import INVESTMENT_ADVISOR_SYSTEM_MESSAGE
from .financial_analyst import FINANCIAL_ANALYST_SYSTEM_MESSAGE

__all__ = [
    "INVESTMENT_ADVISOR_SYSTEM_MESSAGE",
    "FINANCIAL_ANALYST_SYSTEM_MESSAGE",
    "RESEARCH_ANALYST_SYSTEM_MESSAGE",
]
