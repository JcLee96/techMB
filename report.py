#!/usr/bin/env python
"""Render the result tables from results/*.json. No model is loaded.

    python report.py
    python report.py --markdown > docs/RESULTS.md
"""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

from techmb import report                                        # noqa: E402

if __name__ == "__main__":
    raise SystemExit(report.main())
