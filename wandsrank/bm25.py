"""Okapi BM25 implemented on a scipy sparse matrix (no external dependency).

All BM25 term weights are pre-computed into a (docs x vocab) CSC matrix, so
scoring a query is one column-slice + row-sum over the whole corpus.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import scipy.sparse as sp


class BM25Index:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(docs_tokens)
        counters = [Counter(t) for t in docs_tokens]
        doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        avgdl = float(doc_len.mean()) if self.n_docs and doc_len.mean() > 0 else 1.0

        df: Counter = Counter()
        for c in counters:
            df.update(c.keys())
        self.vocab = {t: i for i, t in enumerate(df)}
        n_vocab = len(self.vocab)
        dfv = np.zeros(n_vocab)
        for t, i in self.vocab.items():
            dfv[i] = df[t]
        self.idf = np.log(1.0 + (self.n_docs - dfv + 0.5) / (dfv + 0.5))

        rows, cols, vals = [], [], []
        for i, c in enumerate(counters):
            if not c:
                continue
            js = np.fromiter((self.vocab[t] for t in c), dtype=np.int64, count=len(c))
            fs = np.fromiter(c.values(), dtype=np.float64, count=len(c))
            norm = k1 * (1.0 - b + b * doc_len[i] / avgdl)
            w = self.idf[js] * fs * (k1 + 1.0) / (fs + norm)
            rows.append(np.full(len(js), i, dtype=np.int64))
            cols.append(js)
            vals.append(w)
        if rows:
            r, c_, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        else:
            r = c_ = np.zeros(0, dtype=np.int64)
            v = np.zeros(0)
        self.M = sp.csc_matrix((v, (r, c_)), shape=(self.n_docs, n_vocab))

    def score(self, query_tokens: list[str]) -> np.ndarray:
        """BM25 score of every document for one query (unique query terms)."""
        idx = [self.vocab[t] for t in set(query_tokens) if t in self.vocab]
        if not idx:
            return np.zeros(self.n_docs)
        return np.asarray(self.M[:, idx].sum(axis=1)).ravel()

    def top_k(self, query_tokens: list[str], k: int = 100):
        s = self.score(query_tokens)
        k = min(k, self.n_docs)
        if k <= 0:
            return np.zeros(0, dtype=int), np.zeros(0)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        idx = idx[s[idx] > 0]
        return idx, s[idx]
