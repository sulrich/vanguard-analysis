"""
analysis.py - tax-location analysis and rebalancing recommendations.

this module operates on enriched holdings (output of enrichment.enrich_holdings).
it is intentionally decoupled from parsing and enrichment so it can be run
independently or swapped out for a different scoring model.

tax-location strategy being implemented:
  - dividend-generating positions belong in tax-advantaged accounts (IRAs)
    to avoid annual ordinary income tax on distributions
  - growth-oriented (low/no dividend) positions belong in taxable accounts
    where you only pay capital gains on eventual sale
  - muni bond funds (e.g., VTEAX) are tax-exempt and are correctly placed
    in taxable accounts -- they are flagged as exceptions

note on VTCLX / VTMSX: vanguard's tax-managed funds are explicitly designed
for taxable accounts.  they are flagged as intentionally placed regardless
of yield.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
# known exceptions -- funds that are correctly placed in taxable accounts
# regardless of dividend yield
# ---------------------------------------------------------------------------

# tax-exempt muni bond funds: distributions are federally tax-exempt, so
# holding in a taxable account is fine (and holding in an IRA wastes the
# tax exemption)
MUNI_FUNDS = {"VTEAX", "VTEBX", "VMSXX", "VWITX", "VWAHX"}

# vanguard tax-managed funds: specifically designed to minimize taxable
# distributions.  correctly placed in taxable accounts.
TAX_MANAGED_FUNDS = {"VTCLX", "VTMSX", "VTMFX", "VTCAX"}

# money market / cash: not relevant to tax-location decisions
CASH_FUNDS = {"VMFXX", "VMMXX", "VMRXX"}


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

def classify_holdings(
    enriched_holdings: pd.DataFrame,
    dividend_threshold: float = 0.015,
) -> pd.DataFrame:
    """
    classify each position as dividend-generating or growth, and determine
    whether it is correctly placed given its account type.

    parameters
    ----------
    enriched_holdings  : output of enrichment.enrich_holdings(), must have
                         columns: dividend_yield, tax_advantaged, symbol, type
    dividend_threshold : TTM yield cutoff for 'dividend' classification

    returns
    -------
    copy of enriched_holdings with additional columns:
        classification      -- 'dividend' | 'growth' | 'cash' | 'muni' | 'tax_managed'
        correctly_placed    -- True/False/None (None = cash/unclear)
        placement_note      -- human-readable explanation
        annual_div_estimate -- estimated annual dividend income (value * yield)
        tax_drag_estimate   -- annual_div_estimate for misplaced positions (else 0)
    """
    df = enriched_holdings.copy()

    def _classify(row):
        sym = str(row.get("symbol", "") or "").upper()
        if sym in CASH_FUNDS or row.get("type") == "cash":
            return "cash"
        if sym in MUNI_FUNDS:
            return "muni"
        if sym in TAX_MANAGED_FUNDS:
            return "tax_managed"
        yield_ = row.get("dividend_yield")
        if pd.isna(yield_) or yield_ is None:
            return "unknown"
        return "dividend" if yield_ >= dividend_threshold else "growth"

    def _correctly_placed(row):
        cls = row["classification"]
        tax_adv = row.get("tax_advantaged", None)
        if cls in ("cash", "muni", "tax_managed"):
            return True   # fine anywhere / correctly placed by design
        if cls == "unknown":
            return None
        if cls == "dividend":
            return bool(tax_adv)   # dividend funds should be in IRAs
        if cls == "growth":
            return not bool(tax_adv)   # growth funds prefer taxable
        return None

    def _placement_note(row):
        cls = row["classification"]
        correct = row["correctly_placed"]
        acct_type = row.get("type", "")
        yield_ = row.get("dividend_yield")
        yield_str = f"{yield_:.1%}" if pd.notna(yield_) and yield_ is not None else "n/a"

        if cls == "cash":
            return "cash/money market -- not relevant to tax location"
        if cls == "muni":
            return f"muni fund ({yield_str} yield) -- tax-exempt, correct in taxable"
        if cls == "tax_managed":
            return "tax-managed fund -- designed for taxable, correctly placed"
        if cls == "unknown":
            return "yield data unavailable -- cannot assess placement"
        if correct is True:
            return f"{cls} ({yield_str} yield) -- correctly placed in {acct_type}"
        if correct is False:
            if cls == "dividend":
                return (
                    f"dividend ({yield_str} yield) in {acct_type} -- "
                    f"consider moving to IRA to shelter distributions"
                )
            else:
                return (
                    f"growth ({yield_str} yield) in {acct_type} -- "
                    f"consider moving to taxable to free IRA space for dividend funds"
                )
        return ""

    df["classification"] = df.apply(_classify, axis=1)
    df["correctly_placed"] = df.apply(_correctly_placed, axis=1)
    df["placement_note"] = df.apply(_placement_note, axis=1)

    # estimated annual income from dividends
    df["annual_div_estimate"] = df.apply(
        lambda r: r["total_value"] * r["dividend_yield"]
        if pd.notna(r.get("dividend_yield")) and pd.notna(r.get("total_value"))
        else 0.0,
        axis=1,
    )

    # tax drag: only counts for misplaced dividend positions in taxable accounts
    df["tax_drag_estimate"] = df.apply(
        lambda r: r["annual_div_estimate"]
        if (r["classification"] == "dividend" and r["correctly_placed"] is False)
        else 0.0,
        axis=1,
    )

    return df


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def misplaced_positions(classified: pd.DataFrame) -> pd.DataFrame:
    """
    return positions that are not correctly placed for tax-location, sorted
    by tax drag (highest priority to fix first).

    excludes cash, muni, tax-managed, and unknown-yield positions.
    """
    actionable = classified[classified["correctly_placed"] == False].copy()
    return actionable.sort_values("tax_drag_estimate", ascending=False)


def rebalancing_report(
    classified: pd.DataFrame,
    account_number: int | str | None = None,
) -> pd.DataFrame:
    """
    produce a clean rebalancing recommendation table.

    optionally filter to a single account.

    returns columns:
        account_number, label, type, symbol, investment_name,
        total_value, dividend_yield, annual_div_estimate,
        classification, correctly_placed, placement_note
    """
    df = classified.copy()
    if account_number is not None:
        df = df[df["account_number"] == int(account_number)]

    cols = [
        "account_number", "label", "type", "owner",
        "symbol", "investment_name",
        "total_value", "dividend_yield", "annual_div_estimate",
        "classification", "correctly_placed", "placement_note",
    ]
    cols = [c for c in cols if c in df.columns]
    return (
        df[cols]
        .sort_values(["correctly_placed", "annual_div_estimate"], ascending=[True, False])
        .reset_index(drop=True)
    )


def portfolio_tax_drag_summary(classified: pd.DataFrame) -> pd.DataFrame:
    """
    summarize estimated annual tax drag by account -- i.e., dividend income
    being generated in taxable accounts that could be sheltered in IRAs.

    returns a dataframe with one row per account showing:
        total_value, total_annual_dividends, misplaced_dividend_income,
        misplaced_positions_count
    """
    grp = (
        classified
        .groupby(["account_number", "label", "type", "owner", "tax_advantaged"])
        .agg(
            total_value=("total_value", "sum"),
            total_annual_dividends=("annual_div_estimate", "sum"),
            misplaced_dividend_income=("tax_drag_estimate", "sum"),
            misplaced_positions_count=("tax_drag_estimate", lambda x: (x > 0).sum()),
        )
        .reset_index()
        .sort_values("misplaced_dividend_income", ascending=False)
    )
    return grp
