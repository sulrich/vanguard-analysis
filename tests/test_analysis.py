"""
test_analysis.py - tests for vanguard_analysis.analysis

covers:
  - classify_holdings: each classification branch (dividend, growth, cash,
    muni, tax_managed, unknown), threshold boundary, correctly_placed logic,
    tax_drag only applies to misplaced dividend positions
  - misplaced_positions: only returns incorrectly placed, sorted by tax drag
  - rebalancing_report: account filter, column presence
  - portfolio_tax_drag_summary: aggregation, misplaced_dividend_income only
    counts taxable accounts with dividend positions
"""

import pandas as pd
import pytest

from vanguard_analysis.analysis import (
    CASH_FUNDS,
    MUNI_FUNDS,
    TAX_MANAGED_FUNDS,
    classify_holdings,
    misplaced_positions,
    portfolio_tax_drag_summary,
    rebalancing_report,
)


# ---------------------------------------------------------------------------
# classify_holdings
# ---------------------------------------------------------------------------

class TestClassifyHoldings:
    def test_adds_classification_column(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        assert "classification" in result.columns

    def test_adds_correctly_placed_column(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        assert "correctly_placed" in result.columns

    def test_adds_annual_div_estimate_column(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        assert "annual_div_estimate" in result.columns

    def test_adds_tax_drag_estimate_column(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        assert "tax_drag_estimate" in result.columns

    def test_cash_fund_classified_as_cash(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vmfxx = result[result["symbol"] == "VMFXX"]
        assert (vmfxx["classification"] == "cash").all()

    def test_muni_fund_classified_as_muni(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vteax = result[result["symbol"] == "VTEAX"]
        assert (vteax["classification"] == "muni").all()

    def test_tax_managed_fund_classified_correctly(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vtclx = result[result["symbol"] == "VTCLX"]
        assert (vtclx["classification"] == "tax_managed").all()

    def test_high_yield_bond_classified_as_dividend(self, enriched_holdings):
        # VWEAX has yield 0.06, well above 0.015 threshold
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vweax = result[result["symbol"] == "VWEAX"]
        assert (vweax["classification"] == "dividend").all()

    def test_low_yield_equity_classified_as_growth(self, enriched_holdings):
        # VFIAX has yield 0.013, below 0.015 threshold
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert (vfiax["classification"] == "growth").all()

    def test_threshold_boundary_below(self, enriched_holdings):
        # VFIAX yield is 0.013; threshold 0.012 -> should be dividend
        result = classify_holdings(enriched_holdings, dividend_threshold=0.012)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert (vfiax["classification"] == "dividend").all()

    def test_threshold_boundary_at(self, enriched_holdings):
        # yield exactly equal to threshold should be classified as dividend
        result = classify_holdings(enriched_holdings, dividend_threshold=0.013)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert (vfiax["classification"] == "dividend").all()

    def test_nan_yield_classified_as_unknown(self, enriched_holdings):
        df = enriched_holdings.copy()
        df.loc[df["symbol"] == "VFIAX", "dividend_yield"] = float("nan")
        result = classify_holdings(df)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert (vfiax["classification"] == "unknown").all()

    def test_does_not_mutate_input(self, enriched_holdings):
        original_cols = set(enriched_holdings.columns)
        classify_holdings(enriched_holdings)
        assert set(enriched_holdings.columns) == original_cols


class TestCorrectlyPlaced:
    def test_dividend_in_ira_is_correctly_placed(self, enriched_holdings):
        # VWEAX (dividend) is in account 10000001 (roth_ira, tax_advantaged=True)
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vweax = result[result["symbol"] == "VWEAX"]
        assert (vweax["correctly_placed"] == True).all()

    def test_dividend_in_brokerage_is_misplaced(self, enriched_holdings):
        # inject a dividend fund into the brokerage account to test misplacement
        df = enriched_holdings.copy()
        brokerage_row = df[df["account_number"] == 10000002].iloc[0].copy()
        brokerage_row["symbol"] = "VWEAX"
        brokerage_row["dividend_yield"] = 0.06
        brokerage_row["yield_fetch_status"] = "ok"
        df = pd.concat([df, brokerage_row.to_frame().T], ignore_index=True)
        result = classify_holdings(df, dividend_threshold=0.015)
        misplaced = result[
            (result["symbol"] == "VWEAX") & (result["account_number"] == 10000002)
        ]
        assert (misplaced["correctly_placed"] == False).all()

    def test_growth_in_brokerage_is_correctly_placed(self, enriched_holdings):
        # VTCLX (tax_managed) is in brokerage (10000002) -> correctly placed
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vtclx = result[result["symbol"] == "VTCLX"]
        assert (vtclx["correctly_placed"] == True).all()

    def test_cash_fund_is_always_correctly_placed(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vmfxx = result[result["symbol"] == "VMFXX"]
        assert (vmfxx["correctly_placed"] == True).all()

    def test_muni_fund_is_always_correctly_placed(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vteax = result[result["symbol"] == "VTEAX"]
        assert (vteax["correctly_placed"] == True).all()

    def test_unknown_yield_correctly_placed_is_none(self, enriched_holdings):
        df = enriched_holdings.copy()
        df.loc[df["symbol"] == "VFIAX", "dividend_yield"] = float("nan")
        result = classify_holdings(df)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert vfiax["correctly_placed"].iloc[0] is None


class TestAnnualDivEstimate:
    def test_estimate_is_value_times_yield(self, enriched_holdings):
        result = classify_holdings(enriched_holdings)
        vweax = result[result["symbol"] == "VWEAX"].iloc[0]
        expected = vweax["total_value"] * vweax["dividend_yield"]
        assert vweax["annual_div_estimate"] == pytest.approx(expected)

    def test_nan_yield_gives_zero_estimate(self, enriched_holdings):
        df = enriched_holdings.copy()
        df.loc[df["symbol"] == "VFIAX", "dividend_yield"] = float("nan")
        result = classify_holdings(df)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert vfiax["annual_div_estimate"].iloc[0] == pytest.approx(0.0)


class TestTaxDragEstimate:
    def test_correctly_placed_dividend_has_zero_drag(self, enriched_holdings):
        # VWEAX in roth_ira -> correctly placed -> no tax drag
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vweax = result[result["symbol"] == "VWEAX"]
        assert (vweax["tax_drag_estimate"] == 0.0).all()

    def test_misplaced_dividend_in_taxable_has_nonzero_drag(self, enriched_holdings):
        # inject a high-yield fund into the brokerage account
        df = enriched_holdings.copy()
        brokerage_row = df[df["account_number"] == 10000002].iloc[0].copy()
        brokerage_row["symbol"] = "VWEAX"
        brokerage_row["investment_name"] = "VANGUARD HIGH YIELD CORP ADMIRAL CL"
        brokerage_row["total_value"] = 10000.0
        brokerage_row["dividend_yield"] = 0.06
        brokerage_row["yield_fetch_status"] = "ok"
        df = pd.concat([df, brokerage_row.to_frame().T], ignore_index=True)
        result = classify_holdings(df, dividend_threshold=0.015)
        misplaced = result[
            (result["symbol"] == "VWEAX") & (result["account_number"] == 10000002)
        ]
        assert misplaced["tax_drag_estimate"].iloc[0] == pytest.approx(600.0)

    def test_growth_fund_has_zero_drag_even_if_misplaced(self, enriched_holdings):
        # VFIAX (growth) is in an IRA -- technically suboptimal but not generating
        # tax drag in the sense we're measuring (it doesn't produce dividend income)
        result = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        vfiax = result[result["symbol"] == "VFIAX"]
        assert (vfiax["tax_drag_estimate"] == 0.0).all()


# ---------------------------------------------------------------------------
# misplaced_positions
# ---------------------------------------------------------------------------

class TestMisplacedPositions:
    def test_returns_only_misplaced(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        result = misplaced_positions(classified)
        assert (result["correctly_placed"] == False).all()

    def test_sorted_by_tax_drag_descending(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        result = misplaced_positions(classified)
        if len(result) > 1:
            drags = result["tax_drag_estimate"].tolist()
            assert drags == sorted(drags, reverse=True)

    def test_excludes_cash_and_muni(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = misplaced_positions(classified)
        assert "VMFXX" not in result["symbol"].values
        assert "VTEAX" not in result["symbol"].values


# ---------------------------------------------------------------------------
# rebalancing_report
# ---------------------------------------------------------------------------

class TestRebalancingReport:
    def test_returns_dataframe(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = rebalancing_report(classified)
        assert isinstance(result, pd.DataFrame)

    def test_has_key_columns(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = rebalancing_report(classified)
        for col in (
            "symbol", "total_value", "classification",
            "correctly_placed", "placement_note",
        ):
            assert col in result.columns

    def test_account_filter(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = rebalancing_report(classified, account_number=10000001)
        assert (result["account_number"] == 10000001).all()

    def test_no_filter_returns_all_accounts(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = rebalancing_report(classified, account_number=None)
        assert result["account_number"].nunique() == enriched_holdings["account_number"].nunique()


# ---------------------------------------------------------------------------
# portfolio_tax_drag_summary
# ---------------------------------------------------------------------------

class TestPortfolioTaxDragSummary:
    def test_returns_dataframe(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = portfolio_tax_drag_summary(classified)
        assert isinstance(result, pd.DataFrame)

    def test_one_row_per_account(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = portfolio_tax_drag_summary(classified)
        assert len(result) == enriched_holdings["account_number"].nunique()

    def test_has_expected_columns(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings)
        result = portfolio_tax_drag_summary(classified)
        for col in (
            "total_value", "total_annual_dividends",
            "misplaced_dividend_income", "misplaced_positions_count",
        ):
            assert col in result.columns

    def test_ira_accounts_have_zero_drag(self, enriched_holdings):
        classified = classify_holdings(enriched_holdings, dividend_threshold=0.015)
        result = portfolio_tax_drag_summary(classified)
        ira_rows = result[result["tax_advantaged"] == True]
        # dividend funds in IRAs are correctly placed -- no drag
        assert (ira_rows["misplaced_dividend_income"] == 0.0).all()
