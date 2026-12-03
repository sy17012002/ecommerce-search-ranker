"""Product store + feature engineering for (query, product) pairs.

Every feature is computable at query time from the query text, the product
record, and the candidate pool itself -- no labels are ever used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .text import tokenize

LEXICAL_FEATURES = [
    # sizes / popularity
    "q_len", "title_len", "log_desc_len", "n_feat",
    "log_rating_count", "avg_rating", "log_review_count",
    # query-term coverage in each product field
    "q_in_title", "q_in_class", "q_in_cat", "q_in_desc", "q_in_feat",
    "all_in_title", "phrase_in_title", "jaccard_title",
    # head-noun heuristics: the last query token is usually the thing being sold
    "last_in_title", "last_in_class", "last_in_cat",
    # retrieval scores, raw / normalized within the pool
    "bm25_title", "bm25_full", "bm25_title_norm", "bm25_full_norm",
    "bm25_title_rank", "bm25_full_rank",
    # query-intent proxy: how concentrated the pool is on this product's class
    "class_share", "top_class_share",
]

NEURAL_COLUMNS = ("dense_zs", "dense_ft", "ce_zs", "ce_ft")


def feature_names(neural_cols=()) -> list[str]:
    names = list(LEXICAL_FEATURES)
    for c in neural_cols:
        names += [c, f"{c}_z", f"{c}_rank"]
    return names


class ProductStore:
    """Pre-tokenized product catalogue (built once, reused everywhere)."""

    def __init__(self, prod: pd.DataFrame):
        self.df = prod.reset_index(drop=True)
        df = self.df
        self.pid = df["product_id"].to_numpy()
        self.pid2idx = {int(p): i for i, p in enumerate(self.pid)}
        self.product_class = df["product_class"].to_numpy()

        self.title_tok = [tokenize(x) for x in df["product_name"]]
        class_tok = [tokenize(x) for x in df["product_class"]]
        cat_tok = [tokenize(str(x).replace("/", " ")) for x in df["category"]]
        desc_tok = [tokenize(x) for x in df["product_description"]]
        feat_tok = [tokenize(str(x).replace("|", " ").replace(":", " ")) for x in df["product_features"]]

        self.title_set = [set(t) for t in self.title_tok]
        self.class_set = [set(t) for t in class_tok]
        self.cat_set = [set(t) for t in cat_tok]
        self.desc_set = [set(t) for t in desc_tok]
        self.feat_set = [set(t) for t in feat_tok]
        self.title_str = [" " + " ".join(t) + " " for t in self.title_tok]
        self.full_tok = [t + c + k + d + f for t, c, k, d, f in zip(self.title_tok, class_tok, cat_tok, desc_tok, feat_tok)]

        self.title_len = np.array([len(t) for t in self.title_tok], dtype=float)
        self.log_desc_len = np.log1p([len(d) for d in desc_tok])
        feats = df["product_features"].tolist()
        self.n_feat = np.array([(x.count("|") + 1) if x else 0 for x in feats], dtype=float)
        self.log_rating_count = np.log1p(df["rating_count"].to_numpy(dtype=float))
        self.avg_rating = df["average_rating"].to_numpy(dtype=float)
        self.log_review_count = np.log1p(df["review_count"].to_numpy(dtype=float))


def build_features(pool: pd.DataFrame, store: ProductStore, qtext: dict, neural_cols=()) -> pd.DataFrame:
    """Feature matrix aligned row-for-row with `pool`.

    pool columns: qid, pid, bm25_title, bm25_full, plus any neural score columns
    named in `neural_cols` (e.g. dense_zs, ce_zs). Pool rows of a query must be
    contiguous. pool.index must be a default RangeIndex.
    """
    qtok = {int(q): tokenize(t) for q, t in qtext.items()}
    qids = pool["qid"].to_numpy()
    idxs = np.array([store.pid2idx[int(p)] for p in pool["pid"].to_numpy()])

    rows = []
    for qid, i in zip(qids, idxs):
        q = qtok[int(qid)]
        qs = set(q)
        nq = max(len(qs), 1)
        ts, cs, cats = store.title_set[i], store.class_set[i], store.cat_set[i]
        inter_t = len(qs & ts)
        last = q[-1] if q else None
        phrase = (" " + " ".join(q) + " ") if q else None
        rows.append((
            len(q), store.title_len[i], store.log_desc_len[i], store.n_feat[i],
            store.log_rating_count[i], store.avg_rating[i], store.log_review_count[i],
            inter_t / nq, len(qs & cs) / nq, len(qs & cats) / nq,
            len(qs & store.desc_set[i]) / nq, len(qs & store.feat_set[i]) / nq,
            float(bool(qs) and inter_t == len(qs)),
            float(phrase is not None and phrase in store.title_str[i]),
            inter_t / max(len(qs | ts), 1),
            float(last in ts), float(last in cs), float(last in cats),
        ))
    cols = LEXICAL_FEATURES[:LEXICAL_FEATURES.index("bm25_title")]
    f = pd.DataFrame(rows, columns=cols)

    work = pd.DataFrame({"qid": qids})
    for c in ("bm25_title", "bm25_full"):
        work[c] = pool[c].to_numpy()
        f[c] = work[c]
    g = work.groupby("qid", sort=False)
    for c in ("bm25_title", "bm25_full"):
        mx = g[c].transform("max")
        f[f"{c}_norm"] = np.where(mx > 0, work[c] / mx.where(mx > 0, 1.0), 0.0)
        f[f"{c}_rank"] = g[c].rank(ascending=False, method="min")

    # class concentration of the pool / of the BM25 top-10
    work["cls"] = store.product_class[idxs]
    work["r"] = f["bm25_full_rank"].to_numpy()
    size = work.groupby("qid", sort=False)["cls"].transform("size")
    f["class_share"] = work.groupby(["qid", "cls"], sort=False)["cls"].transform("size") / size
    top = work[work["r"] <= 10]
    cnt = top.groupby(["qid", "cls"]).size().rename("n_top")
    n_top = work.join(cnt, on=["qid", "cls"])["n_top"].fillna(0.0).to_numpy()
    f["top_class_share"] = n_top / 10.0

    for c in neural_cols:
        work[c] = pool[c].to_numpy()
        gg = work.groupby("qid", sort=False)[c]
        f[c] = work[c]
        f[f"{c}_z"] = ((work[c] - gg.transform("mean")) / (gg.transform("std").fillna(0.0) + 1e-9)).to_numpy()
        f[f"{c}_rank"] = gg.rank(ascending=False, method="min").to_numpy()

    f.index = pool.index
    f = f[feature_names(neural_cols)].astype(float)
    return f.fillna(0.0)
