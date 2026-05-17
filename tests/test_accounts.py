"""
test_accounts.py - tests for vanguard_analysis.accounts

covers:
  - filter_by_account: correct rows, unknown account returns empty
  - filter_by_type: single type, list of types, unknown type
  - filter_by_owner: known owner, unknown owner
  - tax_advantaged / taxable: mutual exclusivity, correct rows
  - account_summary: shape, aggregation correctness
  - holdings_for_account: sort order
  - dividend_history: correct transaction types included/excluded
  - distribution_summary: aggregation per symbol
"""

import pandas as pd
import pytest

from vanguard_analysis.accounts import (
    account_summary,
    distribution_summary,
    dividend_history,
    filter_by_account,
    filter_by_owner,
    filter_by_type,
    holdings_for_account,
    tax_advantaged,
    taxable,
    transactions_for_account,
)


class TestFilterByAccount:
    def test_returns_correct_rows(self, holdings):
        result = filter_by_account(holdings, 10000001)
        assert (result["account_number"] == 10000001).all()

    def test_unknown_account_returns_empty(self, holdings):
        result = filter_by_account(holdings, 99999999)
        assert len(result) == 0

    def test_accepts_string_account_number(self, holdings):
        result = filter_by_account(holdings, "10000001")
        assert len(result) > 0

    def test_does_not_mutate_input(self, holdings):
        original_len = len(holdings)
        filter_by_account(holdings, 10000001)
        assert len(holdings) == original_len


class TestFilterByType:
    def test_single_type(self, holdings):
        result = filter_by_type(holdings, "brokerage")
        assert (result["type"] == "brokerage").all()

    def test_list_of_types(self, holdings):
        result = filter_by_type(holdings, ["roth_ira", "traditional_ira"])
        assert set(result["type"].unique()).issubset({"roth_ira", "traditional_ira"})

    def test_unknown_type_returns_empty(self, holdings):
        result = filter_by_type(holdings, "nonexistent_type")
        assert len(result) == 0

    def test_all_types_covered(self, holdings):
        ira = filter_by_type(holdings, ["roth_ira", "traditional_ira", "brokerage"])
        assert len(ira) == len(holdings)


class TestFilterByOwner:
    def test_known_owner(self, holdings):
        result = filter_by_owner(holdings, "alice")
        assert (result["owner"] == "alice").all()
        assert len(result) == len(holdings)  # all accounts owned by alice in fixtures

    def test_unknown_owner_returns_empty(self, holdings):
        result = filter_by_owner(holdings, "nobody")
        assert len(result) == 0


class TestTaxAdvantagedTaxable:
    def test_tax_advantaged_returns_ira_rows(self, holdings):
        result = tax_advantaged(holdings)
        assert (result["tax_advantaged"] == True).all()

    def test_taxable_returns_brokerage_rows(self, holdings):
        result = taxable(holdings)
        assert (result["tax_advantaged"] == False).all()

    def test_mutually_exclusive(self, holdings):
        adv = tax_advantaged(holdings)
        tax = taxable(holdings)
        assert len(set(adv.index) & set(tax.index)) == 0

    def test_union_is_full_set(self, holdings):
        adv = tax_advantaged(holdings)
        tax = taxable(holdings)
        assert len(adv) + len(tax) == len(holdings)


class TestAccountSummary:
    def test_one_row_per_account(self, holdings):
        result = account_summary(holdings)
        assert len(result) == holdings["account_number"].nunique()

    def test_has_expected_columns(self, holdings):
        result = account_summary(holdings)
        for col in ("account_number", "label", "type", "positions", "total_value"):
            assert col in result.columns

    def test_total_value_sums_correctly(self, holdings):
        result = account_summary(holdings)
        assert result["total_value"].sum() == pytest.approx(holdings["total_value"].sum())

    def test_position_count_correct(self, holdings):
        result = account_summary(holdings)
        row = result[result["account_number"] == 10000001].iloc[0]
        expected = len(holdings[holdings["account_number"] == 10000001])
        assert row["positions"] == expected

    def test_sorted_by_total_value_descending(self, holdings):
        result = account_summary(holdings)
        values = result["total_value"].tolist()
        assert values == sorted(values, reverse=True)


class TestHoldingsForAccount:
    def test_returns_only_target_account(self, holdings):
        result = holdings_for_account(holdings, 10000001)
        assert (result["account_number"] == 10000001).all()

    def test_sorted_by_total_value_descending(self, holdings):
        result = holdings_for_account(holdings, 10000001)
        values = result["total_value"].tolist()
        assert values == sorted(values, reverse=True)


class TestTransactionsForAccount:
    def test_returns_only_target_account(self, txns):
        result = transactions_for_account(txns, 10000001)
        assert (result["account_number"] == 10000001).all()

    def test_filter_by_single_type(self, txns):
        result = transactions_for_account(txns, 10000001, transaction_type="Buy")
        assert (result["transaction_type"] == "Buy").all()

    def test_filter_by_list_of_types(self, txns):
        result = transactions_for_account(
            txns, 10000001, transaction_type=["Buy", "Dividend"]
        )
        assert set(result["transaction_type"].unique()).issubset({"Buy", "Dividend"})

    def test_sorted_by_trade_date_descending(self, txns):
        result = transactions_for_account(txns, 10000001)
        dates = result["trade_date"].tolist()
        assert dates == sorted(dates, reverse=True)


class TestDividendHistory:
    def test_includes_dividend_type(self, txns):
        result = dividend_history(txns)
        assert "Dividend" in result["transaction_type"].values

    def test_excludes_buy_type(self, txns):
        result = dividend_history(txns)
        assert "Buy" not in result["transaction_type"].values

    def test_account_filter(self, txns):
        result = dividend_history(txns, account_number=10000001)
        assert (result["account_number"] == 10000001).all()

    def test_no_account_filter_returns_all_divs(self, txns):
        all_divs = dividend_history(txns)
        acct_divs = dividend_history(txns, account_number=10000001)
        assert len(all_divs) >= len(acct_divs)


class TestDistributionSummary:
    def test_returns_dataframe(self, txns):
        result = distribution_summary(txns)
        assert isinstance(result, pd.DataFrame)

    def test_has_total_distributions_column(self, txns):
        result = distribution_summary(txns)
        assert "total_distributions" in result.columns

    def test_vweax_total_correct(self, txns):
        # fixture has two VWEAX dividends of 1500.00 each in account 10000001
        result = distribution_summary(txns)
        vweax = result[result["symbol"] == "VWEAX"]
        assert len(vweax) == 1
        assert vweax["total_distributions"].iloc[0] == pytest.approx(3000.00)

    def test_account_filter(self, txns):
        result = distribution_summary(txns, account_number=10000003)
        assert (result["account_number"] == 10000003).all()
