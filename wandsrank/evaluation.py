"""Evaluate many rankers on the same queries and produce the ablation table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import METRIC_COLS, bootstrap_ci, paired_bootstrap, per_query_metrics


def run_from_rows(rows: pd.DataFrame, score) -> pd.DataFrame:
    return pd.DataFrame({"qid": rows["qid"].to_numpy(), "pid": rows["pid"].to_numpy(), "score": np.asarray(score, float)})


def evaluate_methods(runs: dict, qrels: dict, qids, baseline: str, judged_only: bool = False,
                     n_boot: int = 2000, seed: int = 0):
    """Return (summary, per_query).

    summary has one row per method: mean metrics, a 95% bootstrap CI for NDCG@10,
    and a paired bootstrap of NDCG@10 against `baseline` (diff, CI, p-value).
    per_query is a wide frame of per-query NDCG@10 per method.
    """
    per_q = {name: per_query_metrics(run, qrels, qids, judged_only=judged_only) for name, run in runs.items()}
    base = per_q[baseline]["ndcg10"].to_numpy()
    rows = []
    for name, pq in per_q.items():
        v = pq["ndcg10"].to_numpy()
        lo, hi = bootstrap_ci(v, n_boot, seed)
        d, dlo, dhi, p = (float("nan"),) * 4 if name == baseline else paired_bootstrap(v, base, n_boot, seed)
        row = {"method": name, "n_queries": int(np.sum(~np.isnan(v)))}
        row.update({m: float(np.nanmean(pq[m])) for m in METRIC_COLS})
        row.update({"ndcg10_ci_lo": lo, "ndcg10_ci_hi": hi, "d_ndcg10_vs_base": d,
                    "d_ci_lo": dlo, "d_ci_hi": dhi, "p_value": p})
        rows.append(row)
    summary = pd.DataFrame(rows)
    wide = pd.DataFrame({name: pq["ndcg10"] for name, pq in per_q.items()})
    wide.index.name = "qid"
    return summary, wide


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Minimal DataFrame -> GitHub markdown table (avoids the tabulate dependency)."""
    cols = list(df.columns)

    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else floatfmt.format(x)
        return str(x)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def pretty_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact version of the summary for README / reporting."""
    out = pd.DataFrame({
        "Method": summary["method"],
        "n": summary["n_queries"],
        "NDCG@5": summary["ndcg5"],
        "NDCG@10": summary["ndcg10"],
        "95% CI (NDCG@10)": [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(summary["ndcg10_ci_lo"], summary["ndcg10_ci_hi"])],
        "MRR@10": summary["mrr10"],
        "P(Exact)@10": summary["p_exact10"],
        "dNDCG@10 vs BM25": [
            "-" if np.isnan(d) else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] (p={p:.3f})"
            for d, lo, hi, p in zip(summary["d_ndcg10_vs_base"], summary["d_ci_lo"], summary["d_ci_hi"], summary["p_value"])
        ],
    })
    return out
