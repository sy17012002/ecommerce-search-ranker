"""Ranking metrics + bootstrap confidence intervals.

Gains: Exact=2, Partial=1, Irrelevant/unjudged=0, with exponential gain
(2^g - 1), the usual NDCG convention. The ideal ranking is always built from
ALL judged products of a query (not just the candidates a system returned), so
missing relevant products is penalized.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLS = ["ndcg5", "ndcg10", "mrr10", "p_exact10"]


def _dcg(gains, k: int) -> float:
    g = np.asarray(list(gains)[:k], dtype=float)
    if g.size == 0:
        return 0.0
    return float(np.sum((2.0 ** g - 1.0) / np.log2(np.arange(2, g.size + 2))))


def ndcg_at_k(ranked_gains, ideal_gains, k: int) -> float:
    idcg = _dcg(sorted(ideal_gains, reverse=True), k)
    if idcg <= 0:
        return float("nan")
    return _dcg(ranked_gains, k) / idcg


def mrr_at_k(ranked_gains, k: int, min_gain: int = 2) -> float:
    for i, g in enumerate(list(ranked_gains)[:k]):
        if g >= min_gain:
            return 1.0 / (i + 1)
    return 0.0


def precision_exact_at_k(ranked_gains, k: int) -> float:
    top = list(ranked_gains)[:k]
    return sum(1 for g in top if g >= 2) / float(k)


def per_query_metrics(run: pd.DataFrame, qrels: dict, qids, judged_only: bool = False) -> pd.DataFrame:
    """Per-query metrics for a run with columns [qid, pid, score].

    Queries missing from the run score 0. Ties are broken by product id so the
    result is deterministic. With judged_only=True, unjudged rows are dropped
    from the run before ranking (a common robustness check for pooled labels).
    """
    groups = {q: g for q, g in run.groupby("qid")} if len(run) else {}
    rows = {}
    for q in qids:
        q = int(q)
        judged = qrels.get(q, {})
        ideal = list(judged.values())
        g = groups.get(q)
        if g is None or len(g) == 0:
            gains = []
        else:
            if judged_only:
                g = g[g["pid"].isin(list(judged))]
            g = g.sort_values(["score", "pid"], ascending=[False, True])
            gains = [judged.get(int(p), 0) for p in g["pid"].to_numpy()]
        rows[q] = {
            "ndcg5": ndcg_at_k(gains, ideal, 5),
            "ndcg10": ndcg_at_k(gains, ideal, 10),
            "mrr10": mrr_at_k(gains, 10) if max(ideal, default=0) > 0 else float("nan"),
            "p_exact10": precision_exact_at_k(gains, 10),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean, resampling queries."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0):
    """Paired bootstrap of mean(a - b) over queries. Returns (diff, lo, hi, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[keep]
    if d.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = 2.0 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(p, 1.0))
