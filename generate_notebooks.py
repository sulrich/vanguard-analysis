#!/usr/bin/env -S uv run --project .
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "nbformat>=5.0",
#   "pandas>=2.0",
#   "yfinance>=0.2",
#   "pyyaml>=6.0",
# ]
# ///
"""
generate the vanguard analysis notebooks.

intended to be run from the project root.  three equivalent invocations:

  uv run generate_notebooks.py        # uses project venv (recommended)
  uv run generate-notebooks           # via console script entry point
  python generate_notebooks.py        # if venv is already active

notebooks are written to ./notebooks/ relative to this script.
"""

import sys
from pathlib import Path

# ensure the project root is on sys.path so the local package takes
# precedence over any installed version
_root = Path(__file__).parent.resolve()
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from vanguard_analysis._notebook_gen import build_notebooks

if __name__ == "__main__":
    build_notebooks()
