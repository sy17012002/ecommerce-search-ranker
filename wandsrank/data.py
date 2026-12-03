"""Loading WANDS, building text fields, and deterministic query splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}

# Queries are split into four disjoint groups. Neural models are fine-tuned ONLY
# on "ft"; rankers (LogReg / LambdaMART) are trained on "ltr"; "val" is used for
# early stopping / model selection; "test" is touched once for reporting.
# Keeping "ft" and "ltr" disjoint stops the ranker from over-trusting neural
# scores that were fit on the very queries it trains on.
SPLIT_FRACS = (("ft", 0.45), ("ltr", 0.25), ("val", 0.10), ("test", 0.20))


def _read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def load_wands(data_dir):
    """Return (products, queries, labels). Files are tab-separated .csv files."""
    d = Path(data_dir)
    prod = _read_tsv(d / "product.csv").rename(columns={"category hierarchy": "category"})
    queries = _read_tsv(d / "query.csv")
    labels = _read_tsv(d / "label.csv")

    for c in ("product_name", "product_class", "category", "product_description", "product_features"):
        if c not in prod.columns:
            prod[c] = ""
    for c in ("rating_count", "average_rating", "review_count"):
        if c not in prod.columns:
            prod[c] = "0"
        prod[c] = pd.to_numeric(prod[c], errors="coerce").fillna(0.0)
    prod["product_id"] = prod["product_id"].astype(int)
    prod = prod.drop_duplicates("product_id").reset_index(drop=True)

    queries["query_id"] = queries["query_id"].astype(int)
    if "query_class" not in queries.columns:
        queries["query_class"] = ""

    labels["query_id"] = labels["query_id"].astype(int)
    labels["product_id"] = labels["product_id"].astype(int)
    labels["label"] = labels["label"].str.strip()
    labels["gain"] = labels["label"].map(GAIN)
    labels = labels.dropna(subset=["gain"]).copy()
    labels["gain"] = labels["gain"].astype(int)
    labels = (
        labels.sort_values("gain", ascending=False)
        .drop_duplicates(["query_id", "product_id"])
        .sort_values(["query_id", "product_id"])
        .reset_index(drop=True)
    )
    return prod, queries, labels


def add_text_fields(prod: pd.DataFrame) -> pd.DataFrame:
    """Add `full_text` (for BM25) and `dense_text` (for encoders)."""
    p = prod.copy()
    feats = p["product_features"].str.replace("|", " ", regex=False).str.replace(":", " ", regex=False)
    cat = p["category"].str.replace("/", " ", regex=False)
    p["full_text"] = (
        p["product_name"] + " " + p["product_class"] + " " + cat + " "
        + p["product_description"] + " " + feats
    )
    p["dense_text"] = (
        p["product_name"] + " | " + p["product_class"] + " | " + p["product_description"].str.slice(0, 300)
    )
    return p


def qrels_from_labels(labels: pd.DataFrame) -> dict[int, dict[int, int]]:
    out: dict[int, dict[int, int]] = {}
    for q, p, g in zip(labels["query_id"].to_numpy(), labels["product_id"].to_numpy(), labels["gain"].to_numpy()):
        out.setdefault(int(q), {})[int(p)] = int(g)
    return out


def eligible_queries(queries: pd.DataFrame, qrels: dict, min_judged: int = 10) -> list[int]:
    """Queries with enough judgments and at least one Exact match."""
    ok = []
    for q in queries["query_id"].tolist():
        j = qrels.get(int(q))
        if not j or len(j) < min_judged:
            continue
        if max(j.values()) < 2:
            continue
        ok.append(int(q))
    return sorted(ok)


def make_splits(query_ids, seed: int = 13, fracs=SPLIT_FRACS) -> dict[str, np.ndarray]:
    """Deterministic split of *queries* (never of rows) into disjoint groups."""
    ids = np.array(sorted(set(int(q) for q in query_ids)))
    rng = np.random.default_rng(seed)
    ids = ids[rng.permutation(len(ids))]
    n = len(ids)
    out, start, acc = {}, 0, 0.0
    for i, (name, f) in enumerate(fracs):
        acc += f
        end = n if i == len(fracs) - 1 else int(round(n * acc))
        out[name] = np.sort(ids[start:end])
        start = end
    return out


def limit_per_split(splits: dict[str, np.ndarray], max_per_split: int | None) -> dict[str, np.ndarray]:
    """Cap queries per split (for quick runs). Keeps the first N after the seeded shuffle order."""
    if not max_per_split:
        return splits
    return {k: v[:max_per_split] for k, v in splits.items()}
