"""
test_parser.py - tests for vanguard_analysis.parser

covers:
  - _to_snake column normalization
  - _find_second_header detection and error cases
  - _clean_df unnamed column removal and whitespace stripping
  - parse_csv: split correctness, column names, dtypes, date parsing
  - load_config: missing file, valid file
  - account_map_from_config: shape, dtypes, values
  - attach_account_metadata: merge correctness, unknown account passthrough
  - load(): end-to-end integration
"""

import textwrap
from pathlib import Path

import pandas as pd
import pytest
import yaml

from vanguard_analysis.parser import (
    _clean_df,
    _find_second_header,
    _to_snake,
    account_map_from_config,
    attach_account_metadata,
    load_config,
    parse_csv,
)


# ---------------------------------------------------------------------------
# _to_snake
# ---------------------------------------------------------------------------

class TestToSnake:
    def test_space_to_underscore(self):
        assert _to_snake("Account Number") == "account_number"

    def test_slash_to_underscore(self):
        assert _to_snake("Principal Amount/Fee") == "principal_amount_fee"

    def test_parens_removed(self):
        assert _to_snake("Capital gain (LT)") == "capital_gain_lt"

    def test_already_snake(self):
        assert _to_snake("symbol") == "symbol"

    def test_leading_trailing_whitespace(self):
        assert _to_snake("  Trade Date  ") == "trade_date"

    def test_mixed(self):
        assert _to_snake("Commissions and Fees") == "commissions_and_fees"


# ---------------------------------------------------------------------------
# _find_second_header
# ---------------------------------------------------------------------------

class TestFindSecondHeader:
    def test_finds_trade_date_line(self):
        lines = [
            "Account Number,Symbol,Shares\n",
            "12345,VFIAX,100\n",
            "\n",
            "Account Number,Trade Date,Settlement Date\n",
            "12345,2024-01-01,2024-01-02\n",
        ]
        assert _find_second_header(lines) == 3

    def test_raises_when_missing(self):
        lines = [
            "Account Number,Symbol,Shares\n",
            "12345,VFIAX,100\n",
        ]
        with pytest.raises(ValueError, match="Trade Date"):
            _find_second_header(lines)

    def test_finds_at_line_zero(self):
        # edge case: transaction header is the very first line
        lines = [
            "Account Number,Trade Date,Settlement Date\n",
            "12345,2024-01-01,2024-01-02\n",
        ]
        assert _find_second_header(lines) == 0


# ---------------------------------------------------------------------------
# _clean_df
# ---------------------------------------------------------------------------

class TestCleanDf:
    def test_drops_unnamed_columns(self):
        df = pd.DataFrame({
            "symbol": ["VFIAX"],
            "Unnamed: 5": [None],
            "Unnamed: 6": [None],
        })
        result = _clean_df(df)
        assert "symbol" in result.columns
        assert "Unnamed: 5" not in result.columns
        assert "Unnamed: 6" not in result.columns

    def test_strips_string_whitespace(self):
        df = pd.DataFrame({"name": ["  VFIAX  "], "value": [1.0]})
        result = _clean_df(df)
        assert result["name"].iloc[0] == "VFIAX"

    def test_numeric_columns_unchanged(self):
        df = pd.DataFrame({"shares": [100.5], "price": [50.0]})
        result = _clean_df(df)
        assert result["shares"].iloc[0] == 100.5

    def test_empty_dataframe(self):
        df = pd.DataFrame({"Unnamed: 0": [], "symbol": []})
        result = _clean_df(df)
        assert list(result.columns) == ["symbol"]


# ---------------------------------------------------------------------------
# parse_csv
# ---------------------------------------------------------------------------

class TestParseCsv:
    def test_returns_two_dataframes(self, sample_csv):
        holdings, txns = parse_csv(sample_csv)
        assert isinstance(holdings, pd.DataFrame)
        assert isinstance(txns, pd.DataFrame)

    def test_holdings_row_count(self, sample_csv):
        holdings, _ = parse_csv(sample_csv)
        assert len(holdings) == 6

    def test_txn_row_count(self, sample_csv):
        _, txns = parse_csv(sample_csv)
        assert len(txns) == 4

    def test_holdings_expected_columns(self, sample_csv):
        holdings, _ = parse_csv(sample_csv)
        expected = {
            "account_number", "investment_name", "symbol",
            "shares", "share_price", "total_value",
        }
        assert expected.issubset(set(holdings.columns))

    def test_no_unnamed_columns_in_holdings(self, sample_csv):
        holdings, _ = parse_csv(sample_csv)
        assert not any(c.startswith("unnamed") for c in holdings.columns)

    def test_no_unnamed_columns_in_txns(self, sample_csv):
        _, txns = parse_csv(sample_csv)
        assert not any(c.startswith("unnamed") for c in txns.columns)

    def test_account_number_is_int(self, sample_csv):
        holdings, txns = parse_csv(sample_csv)
        assert holdings["account_number"].dtype == int
        assert txns["account_number"].dtype == int

    def test_trade_date_is_datetime(self, sample_csv):
        _, txns = parse_csv(sample_csv)
        assert pd.api.types.is_datetime64_any_dtype(txns["trade_date"])

    def test_settlement_date_is_datetime(self, sample_csv):
        _, txns = parse_csv(sample_csv)
        assert pd.api.types.is_datetime64_any_dtype(txns["settlement_date"])

    def test_total_value_is_numeric(self, sample_csv):
        holdings, _ = parse_csv(sample_csv)
        assert pd.api.types.is_float_dtype(holdings["total_value"])

    def test_holdings_accounts_present(self, sample_csv):
        holdings, _ = parse_csv(sample_csv)
        assert set(holdings["account_number"].unique()) == {10000001, 10000002, 10000003}

    def test_txn_types_present(self, sample_csv):
        _, txns = parse_csv(sample_csv)
        assert set(txns["transaction_type"].unique()) == {"Dividend", "Buy"}

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_csv(tmp_path / "nonexistent.csv")

    def test_blank_lines_between_tables_handled(self, tmp_path):
        # vanguard exports have variable numbers of blank lines between tables
        csv = textwrap.dedent("""\
            Account Number,Investment Name,Symbol,Shares,Share Price,Total Value,
            10000001,VANGUARD 500 INDEX ADMIRAL CL,VFIAX,10.0,500.0,5000.0,


            Account Number,Trade Date,Settlement Date,Transaction Type,\
Transaction Description,Investment Name,Symbol,Shares,Share Price,\
Principal Amount,Commissions and Fees,Net Amount,Accrued Interest,Account Type,
            10000001,2025-01-01,2025-01-02,Buy,Buy,VANGUARD 500 INDEX ADMIRAL CL,\
VFIAX,1.0,500.0,-500.0,0.0,-500.0,0.0,CASH,
        """)
        p = tmp_path / "test.csv"
        p.write_text(csv)
        holdings, txns = parse_csv(p)
        assert len(holdings) == 1
        assert len(txns) == 1


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_loads_valid_config(self, sample_config_path):
        config = load_config(sample_config_path)
        assert "accounts" in config
        assert "dividend_threshold" in config

    def test_account_count(self, sample_config_path):
        config = load_config(sample_config_path)
        assert len(config["accounts"]) == 3

    def test_dividend_threshold_value(self, sample_config_path):
        config = load_config(sample_config_path)
        assert config["dividend_threshold"] == pytest.approx(0.015)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.yaml")

    def test_account_fields_present(self, sample_config_path):
        config = load_config(sample_config_path)
        for meta in config["accounts"].values():
            assert "label" in meta
            assert "type" in meta
            assert "owner" in meta
            assert "tax_advantaged" in meta


# ---------------------------------------------------------------------------
# account_map_from_config
# ---------------------------------------------------------------------------

class TestAccountMapFromConfig:
    def test_returns_dataframe(self, sample_config):
        result = account_map_from_config(sample_config)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_matches_accounts(self, sample_config):
        result = account_map_from_config(sample_config)
        assert len(result) == len(sample_config["accounts"])

    def test_expected_columns(self, sample_config):
        result = account_map_from_config(sample_config)
        expected = {"account_number", "label", "type", "owner", "tax_advantaged"}
        assert expected.issubset(set(result.columns))

    def test_account_number_is_int(self, sample_config):
        result = account_map_from_config(sample_config)
        assert result["account_number"].dtype == int

    def test_tax_advantaged_is_bool(self, sample_config):
        result = account_map_from_config(sample_config)
        assert result["tax_advantaged"].dtype == bool

    def test_known_account_values(self, sample_config):
        result = account_map_from_config(sample_config)
        row = result[result["account_number"] == 10000001].iloc[0]
        assert row["label"] == "TEST-ROTH-IRA"
        assert row["type"] == "roth_ira"
        assert row["owner"] == "alice"
        assert row["tax_advantaged"] == True  # np.True_ != True identity


# ---------------------------------------------------------------------------
# attach_account_metadata
# ---------------------------------------------------------------------------

class TestAttachAccountMetadata:
    def test_metadata_columns_added(self, sample_csv, sample_config):
        from vanguard_analysis.parser import account_map_from_config
        holdings, _ = parse_csv(sample_csv)
        acct_map = account_map_from_config(sample_config)
        result = attach_account_metadata(holdings, acct_map)
        for col in ("label", "type", "owner", "tax_advantaged"):
            assert col in result.columns

    def test_known_account_gets_correct_label(self, sample_csv, sample_config):
        from vanguard_analysis.parser import account_map_from_config
        holdings, _ = parse_csv(sample_csv)
        acct_map = account_map_from_config(sample_config)
        result = attach_account_metadata(holdings, acct_map)
        rows = result[result["account_number"] == 10000001]
        assert (rows["label"] == "TEST-ROTH-IRA").all()

    def test_unknown_account_gets_nan_metadata(self, sample_config):
        from vanguard_analysis.parser import account_map_from_config
        df = pd.DataFrame({
            "account_number": [99999999],
            "symbol": ["VFIAX"],
            "total_value": [1000.0],
        })
        acct_map = account_map_from_config(sample_config)
        result = attach_account_metadata(df, acct_map)
        assert result["label"].isna().all()

    def test_row_count_preserved(self, sample_csv, sample_config):
        from vanguard_analysis.parser import account_map_from_config
        holdings, _ = parse_csv(sample_csv)
        original_len = len(holdings)
        acct_map = account_map_from_config(sample_config)
        result = attach_account_metadata(holdings, acct_map)
        assert len(result) == original_len


# ---------------------------------------------------------------------------
# load() -- end-to-end integration
# ---------------------------------------------------------------------------

class TestLoad:
    def test_returns_three_items(self, sample_csv, sample_config_path):
        from vanguard_analysis.parser import load
        result = load(sample_csv, sample_config_path)
        assert len(result) == 3

    def test_holdings_has_metadata(self, parsed):
        holdings, _, _ = parsed
        assert "label" in holdings.columns
        assert "tax_advantaged" in holdings.columns

    def test_txns_has_metadata(self, parsed):
        _, txns, _ = parsed
        assert "label" in txns.columns
        assert "type" in txns.columns

    def test_config_returned(self, parsed):
        _, _, config = parsed
        assert "accounts" in config
        assert "dividend_threshold" in config

    def test_brokerage_account_not_tax_advantaged(self, parsed):
        holdings, _, _ = parsed
        brokerage = holdings[holdings["account_number"] == 10000002]
        assert (brokerage["tax_advantaged"] == False).all()

    def test_ira_account_is_tax_advantaged(self, parsed):
        holdings, _, _ = parsed
        ira = holdings[holdings["account_number"] == 10000001]
        assert (ira["tax_advantaged"] == True).all()
