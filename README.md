# vanguard_analysis

offline portfolio analysis for vanguard accounts.  built around the OFX CSV
export from vanguard.com.

## requirements

- python >= 3.11
- uv (https://docs.astral.sh/uv/getting-started/installation/)

## setup

```bash
git clone <repo>
cd vanguard_analysis
uv sync
```

`uv sync` creates a `.venv/` and installs all dependencies from `uv.lock`.
no manual pip, virtualenv, or conda steps needed.

## getting the data

1. log into vanguard.com
2. go to "my accounts" and select the portfolio or holdings view
3. export as CSV (OFX format) - the export covers all accounts in one file
4. copy the downloaded file to data/:

```bash
cp ~/Downloads/OfxDownload.csv data/
```

## running the notebooks

```bash
uv run jupyter notebook
```

open `notebooks/01_holdings_overview.ipynb` or `notebooks/02_tax_location_analysis.ipynb`.

to regenerate notebooks from source (e.g., after editing _notebook_gen.py):

```bash
# via the standalone script (recommended - works from project root)
uv run generate_notebooks.py

# or via the console script entry point
uv run generate-notebooks
```

## running analysis as a script

```bash
uv run python -c "
from vanguard_analysis import load, enrich_holdings, classify_holdings, portfolio_tax_drag_summary

holdings, txns, config = load('data/OfxDownload.csv', 'data/accounts.yaml')
enriched   = enrich_holdings(holdings, txns=txns)
classified = classify_holdings(enriched, dividend_threshold=config['dividend_threshold'])
print(portfolio_tax_drag_summary(classified).to_string())
"
```

## project layout

```text
vanguard_analysis/          # python package
    parser.py               # CSV ingestion, account metadata mapping
    accounts.py             # per-account views and filtering
    enrichment.py           # dividend yield fetch via yfinance + txn fallback
    analysis.py             # tax-location classification and recommendations
    _notebook_gen.py        # notebook generation logic
    _cli.py                 # console script entry points
data/
    accounts.yaml           # account number -> type/owner mapping (edit this)
    OfxDownload.csv         # your vanguard export (not checked in)
notebooks/
    01_holdings_overview.ipynb
    02_tax_location_analysis.ipynb
generate_notebooks.py       # standalone uv script to regenerate notebooks
pyproject.toml
uv.lock
```

## configuration

edit data/accounts.yaml to:
- update account numbers and types when accounts change
- adjust dividend_threshold (default 0.015 = 1.5% TTM yield)

## adding dependencies

```bash
uv add some-package           # adds to pyproject.toml and updates uv.lock
uv add -group dev some-pkg   # dev-only dependency
```

## notes

- yfinance is an unofficial yahoo finance scraper - treat yields as estimates.
  ref: https://github.com/ranaroussi/yfinance
  if yfinance is unavailable, the enrichment module falls back to deriving
  TTM yield from the transaction history.
- the analysis does not account for capital gains taxes on selling misplaced
  positions.  factor in cost basis before acting on recommendations.
- muni bond funds (e.g., VTEAX) are flagged as correctly placed in taxable
  accounts - their distributions are federally tax-exempt, so holding them
  in an IRA wastes the exemption.
- vanguard tax-managed funds (VTCLX, VTMSX) are correctly placed in taxable
  accounts by design regardless of yield.
