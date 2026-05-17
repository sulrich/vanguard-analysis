"""
vanguard_analysis - offline portfolio analysis for vanguard accounts.

modules:
    parser          -- CSV ingestion and account metadata mapping
    accounts        -- per-account views and filtering
    enrichment      -- dividend yield enrichment via yfinance
    analysis        -- tax-location classification and rebalancing recommendations
    _notebook_gen   -- notebook generation (used by generate_notebooks.py and cli)
    _cli            -- console script entry points (used by pyproject.toml)
"""

from .parser import load, load_config, parse_csv
from .accounts import (
    account_summary,
    dividend_history,
    distribution_summary,
    filter_by_account,
    filter_by_type,
    holdings_for_account,
    tax_advantaged,
    taxable,
    transactions_for_account,
)
from .enrichment import enrich_holdings, yield_summary
from .analysis import (
    classify_holdings,
    misplaced_positions,
    portfolio_tax_drag_summary,
    rebalancing_report,
)

__all__ = [
    "load", "load_config", "parse_csv",
    "account_summary", "dividend_history", "distribution_summary",
    "filter_by_account", "filter_by_type", "holdings_for_account",
    "tax_advantaged", "taxable", "transactions_for_account",
    "enrich_holdings", "yield_summary",
    "classify_holdings", "misplaced_positions",
    "portfolio_tax_drag_summary", "rebalancing_report",
]
