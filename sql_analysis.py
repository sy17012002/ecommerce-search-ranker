#!/usr/bin/env python
"""Step 1: SQL analysis of the WANDS relevance labels.

    python sql_analysis.py --data-dir data/wands
"""
import argparse

from wandsrank.data import load_wands
from wandsrank.sqlrun import run_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/wands")
    ap.add_argument("--sql", default="sql/analysis.sql")
    ap.add_argument("--out-dir", default="results/sql")
    a = ap.parse_args()
    prod, queries, labels = load_wands(a.data_dir)
    run_all(prod, queries, labels, a.sql, a.out_dir)
    print(f"\nCSV copies written to {a.out_dir}/")


if __name__ == "__main__":
    main()
