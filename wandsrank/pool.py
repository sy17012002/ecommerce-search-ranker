"""Candidate generation: BM25 and dense retrieval fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bm25 import BM25Index
from .features import ProductStore
from .text import tokenize


def rrf(rank_lists, k: int = 60):
    """Reciprocal Rank Fusion. Returns (ordered_indices, fused_scores)."""
    sc: dict[int, float] = {}
    for lst in rank_lists:
        for r, i in enumerate(lst, start=1):
            i = int(i)
            if i < 0:
                continue
            sc[i] = sc.get(i, 0.0) + 1.0 / (k + r)
    items = sorted(sc.items(), key=lambda t: (-t[1], t[0]))
    return np.array([i for i, _ in items], dtype=int), np.array([s for _, s in items], dtype=float)


def build_pool(
    qids,
    qtext: dict,
    store: ProductStore,
    bm25_full: BM25Index,
    bm25_title: BM25Index,
    spaces: dict | None = None,
    fuse: tuple = ("dense_zs",),
    n_retrieve: int = 100,
    pool_size: int = 50,
    rrf_k: int = 60,
):
    """Build the rerank pool for each query.

    spaces: name -> DenseSpace (see dense.py). Every space contributes a score
            column to the pool; only those named in `fuse` also contribute
            candidates, so fine-tuned models are compared on the SAME pool as
            the pretrained ones.
    Returns (pool, runs):
      pool - one row per (qid, pid) with rrf / bm25 / dense scores
      runs - full-corpus top-n_retrieve runs per retriever, for baseline metrics
    """
    spaces = spaces or {}
    pids = store.pid
    pool_parts = []
    runs: dict[str, list] = {"bm25": []}
    runs.update({n: [] for n in spaces})

    for qid in qids:
        qid = int(qid)
        q = tokenize(qtext[qid])
        sf, st = bm25_full.score(q), bm25_title.score(q)
        k = min(n_retrieve, len(sf))
        top = np.argpartition(-sf, k - 1)[:k]
        top = top[np.argsort(-sf[top], kind="stable")]
        runs["bm25"].append(pd.DataFrame({"qid": qid, "pid": pids[top], "score": sf[top]}))

        lists = [top]
        for name, sp in spaces.items():
            qv = sp.qvec(qid)
            D, I = sp.index.search(qv[None, :].astype(np.float32), k)
            D, I = D[0], I[0]
            ok = I >= 0
            runs[name].append(pd.DataFrame({"qid": qid, "pid": pids[I[ok]], "score": D[ok]}))
            if name in fuse:
                lists.append(I[ok])

        order, rs = rrf(lists, rrf_k)
        sel, rs = order[:pool_size], rs[:pool_size]
        d = {"qid": qid, "pid": pids[sel], "rrf": rs, "bm25_full": sf[sel], "bm25_title": st[sel]}
        for name, sp in spaces.items():
            d[name] = sp.pemb[sel] @ sp.qvec(qid)
        pool_parts.append(pd.DataFrame(d))

    pool = pd.concat(pool_parts, ignore_index=True)
    runs_df = {n: pd.concat(v, ignore_index=True) for n, v in runs.items()}
    return pool, runs_df
