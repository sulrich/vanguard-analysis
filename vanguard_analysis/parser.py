"""
parser.py - vanguard CSV ingestion and account type mapping.

the vanguard OFX CSV export concatenates two tables in a single file:
  1. a holdings snapshot (current positions)
  2. a transaction history

this module splits them apart, normalizes column names, and merges in
account metadata from the accounts.yaml config file.
"""

import io
from pathlib import Path

import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path) -> dict:
    """load accounts.yaml and return the parsed config dict."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    with open(config_path) as f:
        return yaml.safe_load(f)


def account_map_from_config(config: dict) -> pd.DataFrame:
    """
    convert the accounts section of the config into a dataframe suitable
    for merging onto holdings/transactions.

    returns a dataframe with columns:
        account_number, label, type, owner, tax_advantaged
    """
    rows = []
    for acct_num, meta in config["accounts"].items():
        rows.append({
            "account_number": int(acct_num),
            "label":          meta["label"],
            "type":           meta["type"],
            "owner":          meta["owner"],
            "tax_advantaged": meta["tax_advantaged"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def _find_second_header(lines: list[str]) -> int:
    """
    the vanguard CSV has two header rows.  find the index of the second one
    (the transaction header) by looking for 'Trade Date'.  returns the line
    index, or raises if not found.
    """
    for i, line in enumerate(lines):
        if "Trade Date" in line:
            return i
    raise ValueError(
        "could not find transaction header ('Trade Date') in CSV. "
        "is this a vanguard OFX export?"
    )


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """drop unnamed trailing columns and strip whitespace from string cols."""
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")])
    str_cols = df.select_dtypes(include=["object", "str"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())
    return df


def parse_csv(csv_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    parse a vanguard OFX CSV export into two dataframes.

    parameters
    ----------
    csv_path : path to the CSV file

    returns
    -------
    (holdings, transactions)
        holdings     -- current position snapshot
        transactions -- full transaction history
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(csv_path) as f:
        lines = f.readlines()

    split_idx = _find_second_header(lines)

    # holdings: everything before the transaction header, skip blank lines
    holdings_lines = [l for l in lines[:split_idx] if l.strip()]
    # transactions: from the second header onward, skip blank lines
    txn_lines = [l for l in lines[split_idx:] if l.strip()]

    holdings = pd.read_csv(io.StringIO("".join(holdings_lines)))
    txns = pd.read_csv(io.StringIO("".join(txn_lines)))

    holdings = _clean_df(holdings)
    txns = _clean_df(txns)

    # normalize column names to snake_case
    holdings.columns = [_to_snake(c) for c in holdings.columns]
    txns.columns = [_to_snake(c) for c in txns.columns]

    # ensure account_number is int for consistent merging
    holdings["account_number"] = holdings["account_number"].astype(int)
    txns["account_number"] = txns["account_number"].astype(int)

    # parse transaction dates
    for col in ("trade_date", "settlement_date"):
        if col in txns.columns:
            txns[col] = pd.to_datetime(txns[col], errors="coerce")

    return holdings, txns


def _to_snake(col: str) -> str:
    """convert 'Account Number' -> 'account_number', etc."""
    return (
        col.strip()
           .lower()
           .replace(" ", "_")
           .replace("/", "_")
           .replace("(", "")
           .replace(")", "")
    )


# ---------------------------------------------------------------------------
# account mapping
# ---------------------------------------------------------------------------

def attach_account_metadata(
    df: pd.DataFrame,
    account_map: pd.DataFrame,
) -> pd.DataFrame:
    """
    merge account metadata (label, type, owner, tax_advantaged) onto any
    dataframe that has an 'account_number' column.

    unknown account numbers are kept but will have NaN in metadata columns.
    """
    return df.merge(account_map, on="account_number", how="left")


# ---------------------------------------------------------------------------
# convenience loader -- the typical entry point
# ---------------------------------------------------------------------------

def load(
    csv_path: str | Path,
    config_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    load and enrich holdings and transactions from a vanguard CSV export.

    parameters
    ----------
    csv_path    : path to the vanguard OFX CSV
    config_path : path to accounts.yaml

    returns
    -------
    (holdings, transactions, config)
        both dataframes have account metadata columns attached.
        config is the raw parsed yaml dict (includes dividend_threshold, etc.)
    """
    config = load_config(config_path)
    acct_map = account_map_from_config(config)

    holdings, txns = parse_csv(csv_path)
    holdings = attach_account_metadata(holdings, acct_map)
    txns = attach_account_metadata(txns, acct_map)

    return holdings, txns, config
