"""Pydantic models for LangGraph Multi-Agent Financial System.

This module defines the core data contracts between agents.
All inter-agent communication MUST use these structured models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, Field


# =============================================================================
# Planning & Routing Contracts
# =============================================================================

class Task(BaseModel):
    """A single task in the execution plan."""
    task_id: str = Field(
        description="Unique task identifier. Format: '{agent_role}_{number}' e.g., 'financial_1', 'research_1', 'advisor_1'"
    )
    agent_role: str = Field(
        description="Agent type. MUST be exactly one of: 'financial' (for financial data), 'research' (for news/sentiment), or 'advisor' (for final report synthesis)"
    )
    instruction: str = Field(
        description="Detailed instruction including: 1) Specific ticker symbol, 2) What data to fetch/analyze, 3) Time range if applicable. Example: 'Get AAPL financial metrics including P/E ratio, market cap, and revenue growth'"
    )
    depends_on: List[str] = Field(
        default_factory=list,
        description="List of task_ids that MUST complete before this task can start. Use empty list [] for tasks with no dependencies. Advisor task MUST depend on ALL data collection tasks."
    )


class Plan(BaseModel):
    """The complete execution plan."""
    tasks: List[Task] = Field(
        description="List of tasks to execute in order. Tasks with same depends_on can run in parallel."
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why this plan structure was chosen"
    )


# =============================================================================
# Business Data Contracts
# =============================================================================

class FinancialMetrics(BaseModel):
    """Structured financial metrics for a single ticker.

    Output by Financial Worker Node after MCP tool call and LLM structuring.
    """
    ticker: str = Field(description="Stock ticker symbol")
    current_price: float | None = Field(None, description="Latest closing price")
    market_cap: float | None = Field(None, description="Market capitalization")
    pe_ratio: float | None = Field(None, description="Price-to-Earnings ratio")
    pb_ratio: float | None = Field(None, description="Price-to-Book ratio")
    revenue_growth: float | None = Field(None, description="YoY revenue growth %")
    profit_margin: float | None = Field(None, description="Net profit margin %")
    debt_to_equity: float | None = Field(None, description="Debt to equity ratio")
    financial_health_score: int | None = Field(
        None, ge=0, le=100,
        description="Composite financial health score (0-100)"
    )
    raw_data_source: str = Field(
        default="polygon_mcp",
        description="Source of raw data"
    )
    fetched_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when data was fetched"
    )


class NewsSentiment(BaseModel):
    """Structured news sentiment analysis for a single ticker.

    Output by Research Worker Node after MCP tool call and LLM structuring.
    """
    ticker: str = Field(description="Stock ticker symbol")
    sentiment_score: float = Field(
        ge=-1.0, le=1.0,
        description="Overall sentiment score: -1 (very negative) to +1 (very positive)"
    )
    sentiment_label: str = Field(
        description="Human-readable sentiment: 'positive', 'neutral', 'negative'"
    )
    key_themes: List[str] = Field(
        description="Key themes/topics extracted from news"
    )
    risk_signals: List[str] = Field(
        default_factory=list,
        description="Potential risk signals identified"
    )
    opportunity_signals: List[str] = Field(
        default_factory=list,
        description="Potential opportunity signals identified"
    )
    news_count: int = Field(default=0, description="Number of news articles analyzed")
    raw_data_source: str = Field(default="polygon_mcp")
    analyzed_at: datetime = Field(default_factory=datetime.utcnow)


class PeerComparison(BaseModel):
    """Comparison data for peer analysis."""
    primary_ticker: str = Field(description="Main ticker being analyzed")
    peer_tickers: List[str] = Field(description="List of peer tickers")
    metric_comparisons: Dict[str, Dict[str, float]] = Field(
        description="Metric -> {ticker: value} mapping"
    )
    relative_position: str = Field(
        description="Description of where primary ticker stands vs peers"
    )


# =============================================================================
# Advisor Context & Output
# =============================================================================

class AdvisorContextPacket(BaseModel):
    """Complete context passed to Investment Advisor Node.

    This is assembled by the Supervisor from all completed task results.
    """
    user_query: str = Field(description="Original user question")
    financial_data: Dict[str, FinancialMetrics] = Field(
        default_factory=dict,
        description="Map of ticker -> FinancialMetrics"
    )
    news_data: Dict[str, NewsSentiment] = Field(
        default_factory=dict,
        description="Map of ticker -> NewsSentiment"
    )
    peer_comparison: PeerComparison | None = None
    execution_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Execution timestamps, task completion info, etc."
    )


class InvestmentReport(BaseModel):
    """Final structured output from Investment Advisor Node."""
    report_title: str = Field(description="Report title")
    executive_summary: str = Field(description="Key findings and recommendation")
    financial_analysis: str = Field(description="Analysis of financial metrics")
    sentiment_analysis: str = Field(description="Analysis of news sentiment")
    risk_assessment: str = Field(description="Key risks identified")
    investment_thesis: str = Field(description="Bull/bear case analysis")
    conclusion: str = Field(description="Final recommendation with confidence level")
    confidence_level: str = Field(
        description="high / medium / low based on data quality"
    )
    data_sources: List[str] = Field(default_factory=list)
    generated_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="ISO format timestamp"
    )


# =============================================================================
# API Request/Response Models
# =============================================================================

class AnalyzeRequest(BaseModel):
    """Request body for /analyze endpoint."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's investment research question"
    )
    tickers: List[str] = Field(
        default_factory=list,
        description="Optional: specific tickers to analyze"
    )


class AnalyzeResponse(BaseModel):
    """Response from /analyze endpoint."""
    success: bool
    report: InvestmentReport | None = None
    error_message: str | None = None
    execution_time_seconds: float
    tasks_completed: int
    tasks_total: int


# =============================================================================
# Credit Risk Models
# =============================================================================

class CreditPredictionMeta(BaseModel):
    """Metadata for credit risk prediction results."""
    filename: str
    total_records: int
    distribution: dict
    warnings: list[str] = []
    model_version: str
    prediction_timestamp: str


# =============================================================================
# Legacy Models (for backward compatibility)
# =============================================================================

class AdvisorRequest(BaseModel):
    """Legacy single-ticker request."""
    ticker: str = Field(..., min_length=1, max_length=10, pattern=r"^[A-Za-z0-9.]+$")


class StartConversationRequest(BaseModel):
    """Legacy conversation start."""
    ticker: str = Field(..., min_length=1, max_length=10, pattern=r"^[A-Za-z0-9.]+$")
