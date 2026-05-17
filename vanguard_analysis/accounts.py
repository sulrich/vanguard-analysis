"""
accounts.py - per-account views and filtering utilities.

provides account-level slicing of holdings and transactions, with helpers
for grouping by account type/owner.  intentionally separate from any
enrichment or analysis logic.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------

def filter_by_account(
    df: pd.DataFrame,
    account_number: int | str,
) -> pd.DataFrame:
    """return rows for a single account number."""
    return df[df["account_number"] == int(account_number)].copy()


def filter_by_type(
    df: pd.DataFrame,
    account_type: str | list[str],
) -> pd.DataFrame:
    """
    filter to rows matching one or more account types.

    valid types: rollover_ira, roth_ira, traditional_ira, brokerage, cash
    """
    if isinstance(account_type, str):
        account_type = [account_type]
    return df[df["type"].isin(account_type)].copy()


def filter_by_owner(df: pd.DataFrame, owner: str) -> pd.DataFrame:
    """filter to rows for a specific owner (steven, kathleen, joint)."""
    return df[df["owner"] == owner].copy()


def tax_advantaged(df: pd.DataFrame) -> pd.DataFrame:
    """return only rows in tax-advantaged accounts (IRAs)."""
    return df[df["tax_advantaged"] == True].copy()


def taxable(df: pd.DataFrame) -> pd.DataFrame:
    """return only rows in taxable accounts (brokerage, cash)."""
    return df[df["tax_advantaged"] == False].copy()


# ---------------------------------------------------------------------------
# summary views
# ---------------------------------------------------------------------------

def account_summary(holdings: pd.DataFrame) -> pd.DataFrame:
    """
    summarize holdings by account: total value, number of positions.

    returns a dataframe with columns:
        label, type, owner, tax_advantaged, positions, total_value
    """
    grp = (
        holdings
        .groupby(["account_number", "label", "type", "owner", "tax_advantaged"])
        .agg(
            positions=("symbol", "count"),
            total_value=("total_value", "sum"),
        )
        .reset_index()
        .sort_values("total_value", ascending=False)
    )
    return grp


def holdings_for_account(
    holdings: pd.DataFrame,
    account_number: int | str,
) -> pd.DataFrame:
    """
    return the holdings for a single account, sorted by total value descending.
    """
    df = filter_by_account(holdings, account_number)
    df = df.sort_values("total_value", ascending=False)
    return df


def transactions_for_account(
    txns: pd.DataFrame,
    account_number: int | str,
    transaction_type: str | list[str] | None = None,
) -> pd.DataFrame:
    """
    return transactions for a single account, optionally filtered by type.

    transaction_type examples: 'Dividend', 'Buy', ['Dividend', 'Capital gain (LT)']
    """
    df = filter_by_account(txns, account_number)
    if transaction_type is not None:
        if isinstance(transaction_type, str):
            transaction_type = [transaction_type]
        df = df[df["transaction_type"].isin(transaction_type)]
    return df.sort_values("trade_date", ascending=False)


def dividend_history(
    txns: pd.DataFrame,
    account_number: int | str | None = None,
) -> pd.DataFrame:
    """
    return all dividend and capital gain distribution transactions,
    optionally filtered to a single account.

    covers: Dividend, Capital gain (LT), Capital gain (ST),
            Reinvestment, Reinvestment (LT gain), Reinvestment (ST gain)
    """
    dist_types = [
        "Dividend",
        "Capital gain (LT)",
        "Capital gain (ST)",
        "Reinvestment",
        "Reinvestment (LT gain)",
        "Reinvestment (ST gain)",
    ]
    df = txns[txns["transaction_type"].isin(dist_types)].copy()
    if account_number is not None:
        df = filter_by_account(df, account_number)
    return df.sort_values("trade_date", ascending=False)


def distribution_summary(
    txns: pd.DataFrame,
    account_number: int | str | None = None,
) -> pd.DataFrame:
    """
    aggregate total distributions received per symbol (and account) across
    the full transaction history.

    useful for comparing actual historical income vs. forward yield estimates.
    """
    df = dividend_history(txns, account_number)
    grp_cols = ["account_number", "label", "type", "owner", "tax_advantaged",
                "symbol", "investment_name"]
    grp_cols = [c for c in grp_cols if c in df.columns]

    summary = (
        df.groupby(grp_cols)
        .agg(
            total_distributions=("net_amount", "sum"),
            distribution_count=("net_amount", "count"),
            first_distribution=("trade_date", "min"),
            last_distribution=("trade_date", "max"),
        )
        .reset_index()
        .sort_values("total_distributions", ascending=False)
    )
    return summary
