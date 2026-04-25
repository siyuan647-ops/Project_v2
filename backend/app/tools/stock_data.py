"""Stock / financial data: Polygon.io when POLYGON_API_KEY is set, else yfinance."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yfinance as yf

from app.config import settings
from app.tools.tool_logger import logged_tool

logger = logging.getLogger(__name__)

POLYGON_BASE = "https://api.polygon.io"

# 简单的内存缓存：已验证的股票代码
_valid_ticker_cache: set[str] = set()
_invalid_ticker_cache: set[str] = set()


def validate_ticker(ticker: str) -> tuple[bool, str | None]:
    """验证股票代码是否有效。

    Returns:
        (is_valid, error_message)
        is_valid: True if valid, False otherwise
        error_message: None if valid, else error description
    """
    import yfinance as yf

    t = ticker.upper().strip()

    # 检查缓存
    if t in _valid_ticker_cache:
        return True, None
    if t in _invalid_ticker_cache:
        return False, f"股票代码 '{ticker}' 不存在或已退市"

    # 方法1: Polygon API (如果配置了)
    if _use_polygon():
        try:
            ref = _polygon_get(f"/v3/reference/tickers/{t}", {})
            results = ref.get("results")
            if results:
                _valid_ticker_cache.add(t)
                return True, None
            else:
                _invalid_ticker_cache.add(t)
                return False, f"Polygon: 找不到股票代码 '{ticker}'，请检查是否为有效的美股代码"
        except RuntimeError as e:
            # Polygon 返回错误，可能是无效代码或API限制
            if "NOT_FOUND" in str(e) or "404" in str(e):
                _invalid_ticker_cache.add(t)
                return False, f"股票代码 '{ticker}' 不存在，请检查拼写"
            # 其他错误（如网络问题），降级到yfinance
            logger.warning(f"Polygon验证失败，降级到yfinance: {e}")

    # 方法2: Yahoo Finance (备用方案)
    try:
        stock = yf.Ticker(t)
        info = stock.info
        # 如果能获取到有效信息，认为代码有效
        if info and (info.get("symbol") or info.get("regularMarketPrice") or info.get("longName")):
            _valid_ticker_cache.add(t)
            return True, None
        else:
            _invalid_ticker_cache.add(t)
            return False, f"Yahoo Finance: 股票代码 '{ticker}' 不存在或无法获取数据"
    except Exception as e:
        logger.warning(f"Yahoo Finance验证失败: {e}")
        _invalid_ticker_cache.add(t)
        return False, f"无法验证股票代码 '{ticker}'，请检查是否为有效代码"


def clear_ticker_cache(ticker: str | None = None):
    """清除股票代码缓存（用于测试或强制刷新）"""
    global _valid_ticker_cache, _invalid_ticker_cache
    if ticker:
        t = ticker.upper().strip()
        _valid_ticker_cache.discard(t)
        _invalid_ticker_cache.discard(t)
    else:
        _valid_ticker_cache.clear()
        _invalid_ticker_cache.clear()


def _use_polygon() -> bool:
    return bool(settings.POLYGON_API_KEY and settings.POLYGON_API_KEY.strip())


def _polygon_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET api.polygon.io with apiKey query param."""
    q: dict[str, Any] = dict(params or {})
    q["apiKey"] = settings.POLYGON_API_KEY.strip()
    url = f"{POLYGON_BASE}{path}?{urlencode(q)}"
    req = Request(url, headers={"User-Agent": "FinancialPlatform/1.0"})
    try:
        with urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
    except HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"Polygon HTTP {e.code}: {err_body}") from e
    except URLError as e:
        raise RuntimeError(f"Polygon network error: {e}") from e
    data = json.loads(body)
    err = data.get("error") or data.get("message")
    if isinstance(err, str) and err:
        raise RuntimeError(f"Polygon API error: {err}")
    status = data.get("status")
    if status in ("ERROR", "NOT_FOUND"):
        raise RuntimeError(f"Polygon status={status!r} body={body[:500]}")
    return data


def _polygon_daily_bars(ticker: str, from_d: date, to_d: date) -> list[dict[str, Any]]:
    """Fetch daily aggregates (adjusted)."""
    t = ticker.upper()
    path = f"/v2/aggs/ticker/{t}/range/1/day/{from_d.isoformat()}/{to_d.isoformat()}"
    data = _polygon_get(
        path,
        {"adjusted": "true", "sort": "asc", "limit": 50000},
    )
    return list(data.get("results") or [])


def _get_stock_info_polygon(ticker: str) -> str:
    t = ticker.upper()
    ref = _polygon_get(f"/v3/reference/tickers/{t}", {})
    r = ref.get("results")
    if not r:
        return f"No Polygon reference data for ticker '{ticker}'. Verify US symbol and API tier."

    to_d = date.today()
    from_d = to_d - timedelta(days=400)
    bars = _polygon_daily_bars(t, from_d, to_d)
    last_close = None
    high_52w = low_52w = None
    if bars:
        last_close = bars[-1].get("c")
        high_52w = max(b.get("h") or 0 for b in bars)
        low_52w = min(b.get("l") or float("inf") for b in bars)
        if low_52w == float("inf"):
            low_52w = None

    addr = r.get("address") or {}
    country = "N/A"
    if addr.get("city") or addr.get("state"):
        country = f"{addr.get('state', '')} US".strip()

    lines = [
        f"**[{ticker}] Company**: {r.get('name', 'N/A')}",
        f"**[{ticker}] Sector**: {r.get('sic_description', 'N/A')}",
        f"**[{ticker}] Industry**: {r.get('sic_code', 'N/A')}",
        f"**[{ticker}] Country/HQ**: {country}",
        f"**[{ticker}] Market Cap**: {r.get('market_cap', 'N/A')}",
        f"**[{ticker}] Current Price**: ${last_close:.2f}" if last_close else f"**[{ticker}] Current Price**: N/A",
        f"**[{ticker}] 52-Week High**: ${high_52w:.2f}" if high_52w else f"**[{ticker}] 52-Week High**: N/A",
        f"**[{ticker}] 52-Week Low**: ${low_52w:.2f}" if low_52w else f"**[{ticker}] 52-Week Low**: N/A",
        f"**[{ticker}] Shares Outstanding**: {r.get('weighted_shares_outstanding', 'N/A')}",
        f"**[{ticker}] Exchange**: {r.get('primary_exchange', 'N/A')}",
        "",
        f"**[{ticker}] Note**: PE ratio not available from Polygon ticker endpoint. "
        f"To calculate PE: Use Current Price above ÷ EPS from financial statements.",
    ]
    out = "**Source: Polygon.io**\n\n" + "\n".join(lines)
    desc = r.get("description") or ""
    if desc:
        out += f"\n\n**[{ticker}] Business description**: {desc[:900]}"
    return out


def _get_price_history_polygon(ticker: str, period: str = "1y") -> str:
    t = ticker.upper()
    days = {"3mo": 100, "6mo": 190, "1y": 400, "2y": 800}.get(period, 400)
    to_d = date.today()
    from_d = to_d - timedelta(days=days)
    path = f"/v2/aggs/ticker/{t}/range/1/month/{from_d.isoformat()}/{to_d.isoformat()}"
    data = _polygon_get(
        path,
        {"adjusted": "true", "sort": "asc", "limit": 500},
    )
    bars = data.get("results") or []
    if not bars:
        return f"No Polygon monthly bars for '{ticker}'."
    lines = []
    for b in bars:
        ts_ms = b.get("t")
        c = b.get("c")
        if ts_ms is None or c is None:
            continue

        d = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        lines.append(f"{d.strftime('%Y-%m')}: ${float(c):.2f}")
    if not lines:
        return f"No usable Polygon monthly prices for '{ticker}'."
    return "## Monthly Closing Prices (Polygon.io)\n" + "\n".join(lines)


def _extract_key_metrics(financials: dict) -> dict:
    """Extract key financial metrics from raw financial data."""
    metrics = {}
    inc = financials.get("income_statement", {})
    bs = financials.get("balance_sheet", {})
    cf = financials.get("cash_flow_statement", {})

    # Revenue
    rev = inc.get("revenues", {})
    metrics["revenue"] = rev.get("value", rev.get("amount", "N/A"))
    metrics["revenue_unit"] = rev.get("unit", "USD")

    # Net Income
    ni = inc.get("net_income_loss", {})
    metrics["net_income"] = ni.get("value", ni.get("amount", "N/A"))

    # Gross Profit
    gp = inc.get("gross_profit", {})
    metrics["gross_profit"] = gp.get("value", gp.get("amount", "N/A"))

    # Operating Income
    op = inc.get("operating_income_loss", {})
    metrics["operating_income"] = op.get("value", op.get("amount", "N/A"))

    # Total Assets
    ta = bs.get("assets", {})
    metrics["total_assets"] = ta.get("value", ta.get("amount", "N/A"))

    # Total Debt
    td = bs.get("liabilities", {})
    metrics["total_liabilities"] = td.get("value", td.get("amount", "N/A"))

    # Shareholders Equity
    se = bs.get("equity", {})
    metrics["shareholders_equity"] = se.get("value", se.get("amount", "N/A"))

    # Cash
    cash = bs.get("cash_and_cash_equivalents", {})
    metrics["cash"] = cash.get("value", cash.get("amount", "N/A"))

    # Calculate ratios if data available
    try:
        rev_val = float(metrics["revenue"]) if metrics["revenue"] != "N/A" else 0
        ni_val = float(metrics["net_income"]) if metrics["net_income"] != "N/A" else 0
        gp_val = float(metrics["gross_profit"]) if metrics["gross_profit"] != "N/A" else 0
        op_val = float(metrics["operating_income"]) if metrics["operating_income"] != "N/A" else 0
        se_val = float(metrics["shareholders_equity"]) if metrics["shareholders_equity"] != "N/A" else 0
        ta_val = float(metrics["total_assets"]) if metrics["total_assets"] != "N/A" else 0

        if rev_val > 0:
            metrics["gross_margin"] = round(gp_val / rev_val * 100, 2)
            metrics["operating_margin"] = round(op_val / rev_val * 100, 2)
            metrics["net_margin"] = round(ni_val / rev_val * 100, 2)
        if se_val > 0:
            metrics["roe"] = round(ni_val / se_val * 100, 2)
        if ta_val > 0:
            metrics["roa"] = round(ni_val / ta_val * 100, 2)
    except (ValueError, TypeError):
        pass

    return metrics


def _format_metrics_summary(ticker: str, metrics: dict, period: str = "N/A") -> str:
    """Format key metrics into a readable summary."""
    lines = [f"## [{ticker}] Financial Summary (Period: {period})", ""]

    # Income Statement
    lines.append("### Income Statement")
    if metrics.get("revenue") != "N/A":
        lines.append(f"- Revenue: {metrics['revenue']:,.0f} {metrics.get('revenue_unit', 'USD')}")
    if metrics.get("gross_profit") != "N/A":
        lines.append(f"- Gross Profit: {metrics['gross_profit']:,.0f}")
    if metrics.get("operating_income") != "N/A":
        lines.append(f"- Operating Income: {metrics['operating_income']:,.0f}")
    if metrics.get("net_income") != "N/A":
        lines.append(f"- Net Income: {metrics['net_income']:,.0f}")
    lines.append("")

    # Profitability Ratios
    lines.append("### Profitability Ratios")
    if "gross_margin" in metrics:
        lines.append(f"- Gross Margin: {metrics['gross_margin']}%")
    if "operating_margin" in metrics:
        lines.append(f"- Operating Margin: {metrics['operating_margin']}%")
    if "net_margin" in metrics:
        lines.append(f"- Net Margin: {metrics['net_margin']}%")
    if "roe" in metrics:
        lines.append(f"- ROE: {metrics['roe']}%")
    if "roa" in metrics:
        lines.append(f"- ROA: {metrics['roa']}%")
    lines.append("")

    # Balance Sheet
    lines.append("### Balance Sheet Highlights")
    if metrics.get("total_assets") != "N/A":
        lines.append(f"- Total Assets: {metrics['total_assets']:,.0f}")
    if metrics.get("total_liabilities") != "N/A":
        lines.append(f"- Total Liabilities: {metrics['total_liabilities']:,.0f}")
    if metrics.get("shareholders_equity") != "N/A":
        lines.append(f"- Shareholders' Equity: {metrics['shareholders_equity']:,.0f}")
    if metrics.get("cash") != "N/A":
        lines.append(f"- Cash & Equivalents: {metrics['cash']:,.0f}")
    lines.append("")

    return "\n".join(lines)


def _format_financial_block(title: str, obj: Any, budget: int) -> tuple[str, int]:
    if obj is None or obj == {}:
        return "", budget
    raw = json.dumps(obj, indent=2, default=str)
    if len(raw) <= budget:
        return f"## {title}\n{raw}\n", 0
    return f"## {title}\n{raw[:budget]}\n... (truncated)\n", 0


def _get_financial_statements_polygon(ticker: str) -> str:
    """Uses vX reference financials (plan-dependent). Newer /v1 financials APIs may apply on higher tiers."""
    t = ticker.upper()
    try:
        data = _polygon_get(
            "/vX/reference/financials",
            {"ticker": t, "limit": 2, "timeframe": "annual"},  # Reduced from 4 to 2
        )
    except RuntimeError as e:
        return (
            f"[{ticker}] Polygon financials unavailable: {e}\n"
            "Your Polygon plan may require Stock Financials access, or use the newer "
            "stocks/financials/v* endpoints per Polygon docs. Fallback: unset POLYGON_API_KEY "
            "to use yfinance for this tool only is not automatic; add yfinance path if needed."
        )

    results = data.get("results") or []
    if not results:
        return f"[{ticker}] No Polygon financial filings returned."

    parts: list[str] = [f"**[{ticker}] Source: Polygon.io (SEC-derived financials)**\n"]

    # Only process the most recent filing for cleaner output
    row = results[0]
    period = row.get('period_of_report_date', 'N/A')
    fin = row.get("financials") or {}

    # Extract and format key metrics
    metrics = _extract_key_metrics(fin)
    summary = _format_metrics_summary(ticker, metrics, period)
    parts.append(summary)

    # Add raw data note
    parts.append("### Raw Financial Data (Abbreviated)")
    parts.append("Full detailed statements available in source API.")
    parts.append("")

    return "\n".join(parts)


# ── Public API (Polygon if configured, else yfinance) ─────────────────


@logged_tool("get_stock_info")
async def get_stock_info(ticker: str) -> str:
    """Return company summary and key metrics."""
    if _use_polygon():
        try:
            return _get_stock_info_polygon(ticker)
        except Exception as e:
            logger.exception("Polygon get_stock_info failed")
            return f"Polygon stock info failed for '{ticker}': {e}"
    return _get_stock_info_yfinance(ticker)


def _get_stock_info_yfinance(ticker: str) -> str:
    stock = yf.Ticker(ticker)
    info = stock.info
    if not info or info.get("regularMarketPrice") is None:
        return f"No data found for ticker '{ticker}'. Please verify the symbol."

    current_price = info.get("regularMarketPrice") or info.get("currentPrice")
    lines = [
        f"**[{ticker}] Company**: {info.get('longName', 'N/A')}",
        f"**[{ticker}] Sector**: {info.get('sector', 'N/A')}",
        f"**[{ticker}] Industry**: {info.get('industry', 'N/A')}",
        f"**[{ticker}] Country**: {info.get('country', 'N/A')}",
        f"**[{ticker}] Market Cap**: {info.get('marketCap', 'N/A')}",
        f"**[{ticker}] Current Price**: ${current_price:.2f}" if current_price else f"**[{ticker}] Current Price**: N/A",
        f"**[{ticker}] 52-Week High**: ${info.get('fiftyTwoWeekHigh', 'N/A')}",
        f"**[{ticker}] 52-Week Low**: ${info.get('fiftyTwoWeekLow', 'N/A')}",
        f"**[{ticker}] PE Ratio (TTM)**: {info.get('trailingPE', 'N/A')}",
        f"**[{ticker}] Forward PE**: {info.get('forwardPE', 'N/A')}",
        f"**[{ticker}] PB Ratio**: {info.get('priceToBook', 'N/A')}",
        f"**[{ticker}] Dividend Yield**: {info.get('dividendYield', 'N/A')}",
        f"**[{ticker}] Beta**: {info.get('beta', 'N/A')}",
        f"**[{ticker}] Profit Margin**: {info.get('profitMargins', 'N/A')}",
        f"**[{ticker}] Revenue Growth**: {info.get('revenueGrowth', 'N/A')}",
        f"**[{ticker}] Earnings Growth**: {info.get('earningsGrowth', 'N/A')}",
    ]
    summary = info.get("longBusinessSummary", "")
    result = "**Source: Yahoo Finance (yfinance)**\n\n" + "\n".join(lines)
    if summary:
        result += f"\n\n**[{ticker}] Business Summary**: {summary[:600]}"
    return result


@logged_tool("get_financial_statements")
async def get_financial_statements(ticker: str) -> str:
    """Return recent financial statement highlights."""
    if _use_polygon():
        try:
            return _get_financial_statements_polygon(ticker)
        except Exception as e:
            logger.exception("Polygon get_financial_statements failed")
            return f"Polygon financials failed for '{ticker}': {e}"
    return _get_financial_statements_yfinance(ticker)


def _get_financial_statements_yfinance(ticker: str) -> str:
    stock = yf.Ticker(ticker)
    parts: list[str] = [f"**[{ticker}] Source: Yahoo Finance (yfinance)**\n"]

    # Get info for key metrics
    info = stock.info or {}

    # Build structured summary
    lines = [f"## [{ticker}] Financial Summary", ""]

    # Key metrics from info
    lines.append("### Key Financial Metrics")
    if info.get("totalRevenue"):
        lines.append(f"- Revenue: {info['totalRevenue']:,.0f}")
    if info.get("netIncome"):
        lines.append(f"- Net Income: {info['netIncome']:,.0f}")
    if info.get("grossMargins"):
        lines.append(f"- Gross Margin: {info['grossMargins']*100:.1f}%")
    if info.get("operatingMargins"):
        lines.append(f"- Operating Margin: {info['operatingMargins']*100:.1f}%")
    if info.get("profitMargins"):
        lines.append(f"- Net Margin: {info['profitMargins']*100:.1f}%")
    if info.get("returnOnEquity"):
        lines.append(f"- ROE: {info['returnOnEquity']*100:.1f}%")
    if info.get("returnOnAssets"):
        lines.append(f"- ROA: {info['returnOnAssets']*100:.1f}%")
    lines.append("")

    # Valuation
    lines.append("### Valuation Metrics")
    if info.get("trailingPE"):
        lines.append(f"- PE Ratio (TTM): {info['trailingPE']:.2f}")
    if info.get("forwardPE"):
        lines.append(f"- Forward PE: {info['forwardPE']:.2f}")
    if info.get("priceToBook"):
        lines.append(f"- PB Ratio: {info['priceToBook']:.2f}")
    if info.get("enterpriseToEbitda"):
        lines.append(f"- EV/EBITDA: {info['enterpriseToEbitda']:.2f}")
    lines.append("")

    # Balance Sheet
    lines.append("### Balance Sheet Highlights")
    if info.get("totalAssets"):
        lines.append(f"- Total Assets: {info['totalAssets']:,.0f}")
    if info.get("totalDebt"):
        lines.append(f"- Total Debt: {info['totalDebt']:,.0f}")
    if info.get("totalCash"):
        lines.append(f"- Cash: {info['totalCash']:,.0f}")
    if info.get("debtToEquity"):
        lines.append(f"- Debt-to-Equity: {info['debtToEquity']:.2f}")
    lines.append("")

    parts.append("\n".join(lines))

    # Add note about detailed statements
    parts.append("### Detailed Financial Statements")
    parts.append("Raw financial data available via Yahoo Finance API.")

    return "\n".join(parts)


@logged_tool("get_price_history")
async def get_price_history(ticker: str, period: str = "1y") -> str:
    """Return recent price history as a text table."""
    if _use_polygon():
        try:
            return _get_price_history_polygon(ticker, period)
        except Exception as e:
            logger.exception("Polygon get_price_history failed")
            return f"Polygon price history failed for '{ticker}': {e}"
    return _get_price_history_yfinance(ticker, period)


def _get_price_history_yfinance(ticker: str, period: str = "1y") -> str:
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    if hist.empty:
        return f"No price history available for '{ticker}'."
    monthly = hist["Close"].resample("ME").last().dropna()
    lines = [f"{d.strftime('%Y-%m')}: ${v:.2f}" for d, v in monthly.items()]
    return "**Source: Yahoo Finance (yfinance)**\n\n## Monthly Closing Prices\n" + "\n".join(lines)
