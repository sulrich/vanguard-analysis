"""
_cli.py - console script entry points.

thin wrappers so pyproject.toml [project.scripts] has something to point
at.  the actual logic lives in the relevant modules.
"""


def generate_notebooks():
    """entry point for: uv run generate-notebooks"""
    import sys
    from pathlib import Path

    # make the project root importable when invoked as a script
    root = Path(__file__).parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from vanguard_analysis._notebook_gen import build_notebooks
    build_notebooks()
