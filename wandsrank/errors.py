"""Error analysis: where does the best model fail, and where does it lose to BM25?"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL = {2: "Exact", 1: "Partial", 0: "Irrelevant/unjudged"}


def _top_rows(run: pd.DataFrame, qid: int, qrels: dict, store, k: int = 5) -> list[str]:
    g = run[run["qid"] == qid].sort_values(["score", "pid"], ascending=[False, True]).head(k)
    out = []
    for pid in g["pid"].to_numpy():
        i = store.pid2idx[int(pid)]
        gain = qrels.get(qid, {}).get(int(pid), 0)
        out.append(f"  - [{LABEL[gain]}] {store.df.product_name.iat[i]}  _({store.product_class[i]})_")
    return out


def write_error_analysis(path, best_name: str, best_run: pd.DataFrame, base_run: pd.DataFrame,
                         per_q_best: pd.Series, per_q_base: pd.Series, qtext: dict, qrels: dict,
                         store, n: int = 8):
    """Markdown report: lowest-NDCG queries and biggest regressions vs the baseline."""
    df = pd.DataFrame({"best": per_q_best, "base": per_q_base}).dropna()
    df["delta"] = df["best"] - df["base"]
    lines = [f"# Error analysis: {best_name}\n"]

    def block(title, frame):
        lines.append(f"## {title}\n")
        for qid, r in frame.iterrows():
            lines.append(f"**\"{qtext[int(qid)]}\"**  NDCG@10 best={r['best']:.3f}, BM25={r['base']:.3f}")
            lines.append("- best model top-5:")
            lines.extend(_top_rows(best_run, int(qid), qrels, store))
            lines.append("- BM25 top-5:")
            lines.extend(_top_rows(base_run, int(qid), qrels, store))
            lines.append("")

    block(f"{n} lowest-scoring queries (best model)", df.sort_values("best").head(n))
    block(f"{n} biggest regressions vs BM25", df.sort_values("delta").head(n))
    lines.append("## How to read this\n")
    lines.append(
        "Unjudged products count as Irrelevant, so some 'misses' above may be genuinely relevant "
        "products nobody annotated. Check each failure and decide which bucket it falls in: "
        "(a) label gap, (b) vocabulary mismatch, (c) intent/ambiguity (e.g. query names a style, not a product), "
        "(d) head-noun confusion (accessory vs product)."
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
