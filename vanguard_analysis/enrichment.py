"""
enrichment.py - fetch current dividend yield data for holdings.

uses yfinance for TTM yield.  results are cached in-process to avoid
redundant API calls when running multiple analyses in a notebook session.

note: yfinance is an unofficial library that scrapes yahoo finance.
it is not guaranteed to be stable.  treat yields as estimates.
ref: https://github.com/ranaroussi/yfinance
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import pandas as pd
import yfinance as yf


# ---------------------------------------------------------------------------
# per-symbol yield fetch (cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def _fetch_yield(symbol: str) -> float | None:
    """
    fetch TTM dividend yield for a single symbol.  returns yield as a
    decimal (e.g., 0.023 for 2.3%), or None on failure.

    cached so repeated calls within a session don't hit the network again.
    """
    if not symbol or symbol.lower() == "null":
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = yf.Ticker(symbol).info
        raw = info.get("dividendYield") or info.get("yield")
        if raw is None:
            return None
        # yfinance returns yield as a decimal already (0.023, not 2.3)
        return float(raw)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# batch enrichment
# ---------------------------------------------------------------------------

def derive_yield_from_transactions(
    holdings: pd.DataFrame,
    txns: pd.DataFrame,
) -> pd.Series:
    """
    derive an approximate TTM yield from transaction history for each symbol,
    as a fallback when yfinance returns no data.

    method: sum all dividends/distributions in the trailing 12 months per
    symbol, divide by current total_value.

    returns a Series indexed by symbol with yield as a decimal.
    """
    dist_types = [
        "Dividend", "Capital gain (LT)", "Capital gain (ST)",
        "Reinvestment", "Reinvestment (LT gain)", "Reinvestment (ST gain)",
    ]

    cutoff = pd.Timestamp.today() - pd.DateOffset(months=12)
    dist = txns[
        txns["transaction_type"].isin(dist_types) &
        (txns["trade_date"] >= cutoff)
    ].copy()

    # aggregate distributions by symbol
    div_by_symbol = dist.groupby("symbol")["net_amount"].sum()

    # current value by symbol (sum across all accounts)
    val_by_symbol = holdings.groupby("symbol")["total_value"].sum()

    # yield = ttm distributions / current value
    derived = (div_by_symbol / val_by_symbol).dropna()
    derived = derived[derived > 0]
    return derived


def enrich_holdings(
    holdings: pd.DataFrame,
    symbol_col: str = "symbol",
    txns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    add a 'dividend_yield' column to a holdings dataframe by fetching TTM
    yield for each unique symbol via yfinance.  if yfinance returns no data
    for a symbol (e.g., network unavailable or yahoo blocks the request),
    falls back to a yield derived from the transaction history if txns is
    provided.

    parameters
    ----------
    holdings   : dataframe with at least a symbol column
    symbol_col : name of the symbol column (default: 'symbol')
    txns       : optional transactions dataframe for fallback yield derivation

    returns
    -------
    copy of holdings with two new columns:
        dividend_yield      -- TTM yield as a decimal, NaN if unavailable
        yield_fetch_status  -- 'ok', 'txn_derived', 'no_data', or 'skipped'
    """
    df = holdings.copy()

    unique_symbols = df[symbol_col].dropna().unique()
    yield_map: dict[str, float | None] = {}

    for sym in unique_symbols:
        if not sym or str(sym).lower() == "null":
            yield_map[sym] = None
        else:
            yield_map[sym] = _fetch_yield(str(sym))

    # fallback: derive yield from transaction history for symbols with no data
    txn_derived: pd.Series = pd.Series(dtype=float)
    if txns is not None:
        missing = [s for s, v in yield_map.items() if v is None and s]
        if missing:
            txn_derived = derive_yield_from_transactions(holdings, txns)

    def _resolve_yield(sym):
        if not sym or str(sym).lower() == "null":
            return None
        v = yield_map.get(sym)
        if v is not None:
            return v
        return txn_derived.get(sym, None)

    df["dividend_yield"] = df[symbol_col].apply(_resolve_yield)

    def _status(row):
        sym = row[symbol_col]
        if not sym or str(sym).lower() == "null":
            return "skipped"
        if yield_map.get(str(sym)) is not None:
            return "ok"
        if pd.notna(row["dividend_yield"]):
            return "txn_derived"
        return "no_data"

    df["yield_fetch_status"] = df.apply(_status, axis=1)
    return df


def yield_summary(enriched_holdings: pd.DataFrame) -> pd.DataFrame:
    """
    return a deduplicated symbol-level yield table from enriched holdings.
    useful for a quick sanity check of fetched values.
    """
    cols = ["symbol", "investment_name", "dividend_yield", "yield_fetch_status"]
    cols = [c for c in cols if c in enriched_holdings.columns]
    return (
        enriched_holdings[cols]
        .drop_duplicates(subset=["symbol"])
        .sort_values("dividend_yield", ascending=False)
        .reset_index(drop=True)
    )
