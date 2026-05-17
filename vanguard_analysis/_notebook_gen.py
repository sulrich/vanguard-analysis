"""
_notebook_gen.py - notebook generation logic.

called by both the standalone generate_notebooks.py script and the
generate-notebooks console script entry point defined in pyproject.toml.
"""

from pathlib import Path

import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def build_notebooks(nb_dir: Path | None = None) -> None:
    """
    generate the two analysis notebooks.

    parameters
    ----------
    nb_dir : directory to write notebooks into.
             defaults to <project_root>/notebooks/
    """
    if nb_dir is None:
        nb_dir = Path(__file__).parent.parent / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    _build_holdings_overview(nb_dir)
    _build_tax_location_analysis(nb_dir)


# ---------------------------------------------------------------------------
# notebook 1: holdings overview
# ---------------------------------------------------------------------------

def _build_holdings_overview(nb_dir: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# holdings overview\n\n"
           "load and inspect the current vanguard portfolio snapshot across "
           "all accounts."),

        code("""\
from pathlib import Path

# adjust these paths to match your local setup
CSV_PATH    = Path("../data/OfxDownload.csv")
CONFIG_PATH = Path("../data/accounts.yaml")
"""),

        code("""\
import pandas as pd
pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_colwidth", 50)
pd.set_option("display.max_rows", 60)

from vanguard_analysis import load, account_summary

holdings, txns, config = load(CSV_PATH, CONFIG_PATH)

print(f"holdings rows   : {len(holdings)}")
print(f"transaction rows: {len(txns)}")
print(f"dividend threshold: {config['dividend_threshold']:.1%}")
"""),

        md("## account summary"),

        code("account_summary(holdings)"),

        md("## all holdings -- flat view"),

        code("""\
cols = ["label", "type", "owner", "symbol", "investment_name",
        "shares", "share_price", "total_value"]
holdings[cols].sort_values(["label", "total_value"], ascending=[True, False])
"""),

        md("## holdings by account\n\n"
           "set `ACCOUNT_NUMBER` to any value from the account summary above."),

        code("""\
from vanguard_analysis import holdings_for_account

ACCOUNT_NUMBER = 39094608

holdings_for_account(holdings, ACCOUNT_NUMBER)
"""),

        md("## transaction type breakdown"),

        code("""\
txns.groupby(["label", "transaction_type"]).size().rename("count").reset_index()
"""),

        md("## dividend and distribution history\n\n"
           "all dividend and capital gain distribution events across all "
           "accounts."),

        code("""\
from vanguard_analysis import dividend_history

div_hist = dividend_history(txns)
div_hist[["trade_date", "label", "type", "symbol", "investment_name",
          "transaction_type", "net_amount"]].head(30)
"""),

        md("## distribution totals by symbol and account"),

        code("""\
from vanguard_analysis import distribution_summary

distribution_summary(txns)
"""),
    ]

    path = nb_dir / "01_holdings_overview.ipynb"
    with open(path, "w") as f:
        nbf.write(nb, f)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# notebook 2: tax location analysis
# ---------------------------------------------------------------------------

def _build_tax_location_analysis(nb_dir: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""\
# tax-location analysis

assess whether each position is in the optimal account type and identify
rebalancing opportunities.

strategy:
- dividend-generating positions (TTM yield >= threshold) belong in IRAs
- growth positions (low/no dividend) belong in the taxable brokerage
- exceptions: muni funds (tax-exempt, correct in taxable), tax-managed
  funds (designed for taxable), money market / cash funds
"""),

        code("""\
from pathlib import Path

CSV_PATH    = Path("../data/OfxDownload.csv")
CONFIG_PATH = Path("../data/accounts.yaml")

import pandas as pd
pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_colwidth", 60)
pd.set_option("display.max_rows", 60)
"""),

        code("""\
from vanguard_analysis import (
    load, enrich_holdings, yield_summary,
    classify_holdings, rebalancing_report,
    misplaced_positions, portfolio_tax_drag_summary,
)

holdings, txns, config = load(CSV_PATH, CONFIG_PATH)
THRESHOLD = config["dividend_threshold"]
print(f"dividend threshold: {THRESHOLD:.1%}")
"""),

        md("## step 1: fetch dividend yields\n\n"
           "yfinance is queried once per symbol and cached for the session.  "
           "if yfinance is unavailable, yields are derived from the "
           "transaction history."),

        code("""\
# pass txns to enable fallback yield derivation from transaction history
enriched = enrich_holdings(holdings, txns=txns)
yield_summary(enriched)
"""),

        md("## step 2: classify positions"),

        code("""\
classified = classify_holdings(enriched, dividend_threshold=THRESHOLD)

classified.groupby("classification").agg(
    positions=("symbol", "count"),
    total_value=("total_value", "sum"),
    annual_div_estimate=("annual_div_estimate", "sum"),
).reset_index()
"""),

        md("## step 3: portfolio tax drag summary\n\n"
           "estimated annual dividend income landing in taxable accounts "
           "that could be sheltered in IRAs."),

        code("portfolio_tax_drag_summary(classified)"),

        md("## step 4: misplaced positions -- highest priority first"),

        code("""\
misplaced = misplaced_positions(classified)
cols = ["label", "type", "symbol", "investment_name",
        "total_value", "dividend_yield", "annual_div_estimate", "placement_note"]
misplaced[cols]
"""),

        md("## step 5: full rebalancing report\n\n"
           "all positions with placement assessment.  "
           "set `ACCOUNT_NUMBER` to a specific account or `None` for all."),

        code("""\
ACCOUNT_NUMBER = None   # e.g., 39094608

report = rebalancing_report(classified, account_number=ACCOUNT_NUMBER)
report
"""),

        md("## per-account deep dive"),

        code("""\
for acct_num in sorted(holdings["account_number"].unique()):
    acct_label = holdings.loc[holdings["account_number"] == acct_num, "label"].iloc[0]
    report = rebalancing_report(classified, account_number=acct_num)
    misplaced_count = (report["correctly_placed"] == False).sum()

    print(f"\\n{'='*70}")
    print(f"  {acct_label}  (account {acct_num})")
    print(f"  {misplaced_count} misplaced position(s)")
    print(f"{'='*70}")
    display(report[[
        "symbol", "investment_name", "total_value",
        "dividend_yield", "annual_div_estimate",
        "classification", "correctly_placed", "placement_note",
    ]])
"""),

        md("## threshold sensitivity\n\n"
           "adjust the yield threshold and re-run to see how classifications "
           "change."),

        code("""\
# try 0.01 (1%), 0.02 (2%), etc.
CUSTOM_THRESHOLD = 0.02

classified_alt = classify_holdings(enriched, dividend_threshold=CUSTOM_THRESHOLD)
misplaced_alt  = misplaced_positions(classified_alt)
print(f"threshold {CUSTOM_THRESHOLD:.1%}: {len(misplaced_alt)} misplaced positions")
portfolio_tax_drag_summary(classified_alt)
"""),
    ]

    path = nb_dir / "02_tax_location_analysis.ipynb"
    with open(path, "w") as f:
        nbf.write(nb, f)
    print(f"wrote {path}")
