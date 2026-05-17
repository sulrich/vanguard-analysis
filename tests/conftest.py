"""
conftest.py - shared fixtures for the vanguard_analysis test suite.

fixtures are built from in-memory data so tests have no dependency on the
real CSV export or accounts.yaml.  the CSV fixture mirrors the actual
two-table structure vanguard produces.
"""

import textwrap
from pathlib import Path

import pandas as pd
import pytest
import yaml


# ---------------------------------------------------------------------------
# raw CSV content
# ---------------------------------------------------------------------------

# minimal but structurally faithful reproduction of the vanguard OFX export.
# two tables concatenated: holdings snapshot + transaction history.
# trailing comma on each row matches what vanguard actually exports.
SAMPLE_CSV = textwrap.dedent("""\
    Account Number,Investment Name,Symbol,Shares,Share Price,Total Value,
    10000001,VANGUARD 500 INDEX ADMIRAL CL,VFIAX,100.000,500.00,50000.00,
    10000001,VANGUARD HIGH YIELD CORP ADMIRAL CL,VWEAX,5000.000,5.00,25000.00,
    10000001,VANGUARD FEDERAL MONEY MARKET INVESTOR CL,VMFXX,1000.000,1.00,1000.00,
    10000002,VANGUARD TAX MANAGED CAPITAL APPRC ADMIRAL CL,VTCLX,200.000,300.00,60000.00,
    10000002,VANGUARD MUN BOND TAX EXEMPT INDEX ADMIRAL CL,VTEAX,3000.000,20.00,60000.00,
    10000003,VANGUARD TOTAL BOND MARKET INDEX ADMIRAL CL,VBTLX,2000.000,10.00,20000.00,

    Account Number,Trade Date,Settlement Date,Transaction Type,Transaction Description,Investment Name,Symbol,Shares,Share Price,Principal Amount,Commissions and Fees,Net Amount,Accrued Interest,Account Type,
    10000001,2024-12-15,2024-12-16,Dividend,Dividend Received,VANGUARD HIGH YIELD CORP ADMIRAL CL,VWEAX,0.00000,0.0,1500.00,0.0,1500.00,0.0,CASH,
    10000001,2025-03-15,2025-03-16,Dividend,Dividend Received,VANGUARD HIGH YIELD CORP ADMIRAL CL,VWEAX,0.00000,0.0,1500.00,0.0,1500.00,0.0,CASH,
    10000001,2025-03-15,2025-03-16,Buy,Buy,VANGUARD 500 INDEX ADMIRAL CL,VFIAX,1.000,500.00,-500.00,0.0,-500.00,0.0,CASH,
    10000003,2024-12-20,2024-12-21,Dividend,Dividend Received,VANGUARD TOTAL BOND MARKET INDEX ADMIRAL CL,VBTLX,0.00000,0.0,200.00,0.0,200.00,0.0,CASH,
""")

SAMPLE_CONFIG = {
    "accounts": {
        "10000001": {
            "label": "TEST-ROTH-IRA",
            "type": "roth_ira",
            "owner": "alice",
            "tax_advantaged": True,
        },
        "10000002": {
            "label": "TEST-BROKERAGE",
            "type": "brokerage",
            "owner": "alice",
            "tax_advantaged": False,
        },
        "10000003": {
            "label": "TEST-TRAD-IRA",
            "type": "traditional_ira",
            "owner": "alice",
            "tax_advantaged": True,
        },
    },
    "dividend_threshold": 0.015,
}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """write the sample CSV to a temp file and return its path."""
    p = tmp_path / "OfxDownload.csv"
    p.write_text(SAMPLE_CSV)
    return p


@pytest.fixture
def sample_config_path(tmp_path: Path) -> Path:
    """write the sample config to a temp YAML file and return its path."""
    p = tmp_path / "accounts.yaml"
    p.write_text(yaml.dump(SAMPLE_CONFIG))
    return p


@pytest.fixture
def sample_config() -> dict:
    """return the sample config dict directly."""
    return SAMPLE_CONFIG


@pytest.fixture
def parsed(sample_csv, sample_config_path):
    """return (holdings, txns, config) from load() on the sample data."""
    from vanguard_analysis.parser import load
    return load(sample_csv, sample_config_path)


@pytest.fixture
def holdings(parsed):
    return parsed[0]


@pytest.fixture
def txns(parsed):
    return parsed[1]


@pytest.fixture
def enriched_holdings(holdings):
    """
    holdings with a manually-set dividend_yield column -- no yfinance call.

    yields chosen to exercise all classification branches:
      VFIAX  -> 0.013  (below 1.5% threshold -> growth)
      VWEAX  -> 0.060  (above threshold -> dividend)
      VMFXX  -> 0.045  (cash fund by symbol -> overrides yield)
      VTCLX  -> 0.010  (tax-managed fund -> overrides yield)
      VTEAX  -> 0.035  (muni fund -> overrides yield)
      VBTLX  -> 0.040  (above threshold -> dividend)
    """
    yield_map = {
        "VFIAX": 0.013,
        "VWEAX": 0.060,
        "VMFXX": 0.045,
        "VTCLX": 0.010,
        "VTEAX": 0.035,
        "VBTLX": 0.040,
    }
    df = holdings.copy()
    df["dividend_yield"] = df["symbol"].map(yield_map)
    df["yield_fetch_status"] = df["symbol"].apply(
        lambda s: "ok" if s in yield_map else "no_data"
    )
    return df
