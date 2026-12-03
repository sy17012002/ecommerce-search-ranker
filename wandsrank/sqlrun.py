"""Run sql/analysis.sql against WANDS loaded into an in-memory SQLite database."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd


def split_blocks(sql_text: str) -> list[tuple[str, str]]:
    """Split a file into (name, sql) blocks on '-- name: <id>' markers."""
    parts = re.split(r"^--\s*name:\s*(\S+)\s*$", sql_text, flags=re.M)
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def load_into_sqlite(prod: pd.DataFrame, queries: pd.DataFrame, labels: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    prod[["product_id", "product_name", "product_class", "category",
          "rating_count", "average_rating", "review_count"]].to_sql("products", con, index=False)
    queries[["query_id", "query", "query_class"]].to_sql("queries", con, index=False)
    labels[["query_id", "product_id", "label", "gain"]].to_sql("labels", con, index=False)
    con.execute("CREATE INDEX idx_labels_q ON labels(query_id)")
    con.execute("CREATE INDEX idx_labels_p ON labels(product_id)")
    return con


def run_all(prod, queries, labels, sql_path: str, out_dir: str | None = None, echo: bool = True) -> dict:
    con = load_into_sqlite(prod, queries, labels)
    results = {}
    for name, sql in split_blocks(Path(sql_path).read_text()):
        df = pd.read_sql_query(sql, con)
        results[name] = df
        if echo:
            print(f"\n=== {name} ===")
            print(df.to_string(index=False))
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            df.to_csv(Path(out_dir) / f"{name}.csv", index=False)
    con.close()
    return results
