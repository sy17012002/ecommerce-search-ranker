"""Interactive search over the catalogue using the artifacts produced by run_pipeline.py."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .bm25 import BM25Index
from .data import add_text_fields, load_wands
from .features import ProductStore, build_features
from .pool import build_pool

_QID = -1  # synthetic query id used for ad-hoc queries


class SearchEngine:
    def __init__(self, data_dir: str, cache_dir: str = "results/cache", models_dir: str = "results/models",
                 dense_model: str | None = None, ft_model: str | None = None, device: str | None = None):
        prod, _, _ = load_wands(data_dir)
        self.store = ProductStore(add_text_fields(prod))
        self.bm25_full = BM25Index(self.store.full_tok)
        self.bm25_title = BM25Index(self.store.title_tok)

        self.encoders: dict = {}
        self.indexes: dict = {}
        self.pembs: dict = {}
        for name, model in (("dense_zs", dense_model), ("dense_ft", ft_model)):
            if model:
                from .dense import DenseEncoder, VectorIndex
                enc = DenseEncoder(model, device=device, cache_dir=cache_dir)
                pemb = enc.encode_products(self.store.df)
                self.encoders[name], self.pembs[name], self.indexes[name] = enc, pemb, VectorIndex(pemb)

        # Only load rankers whose neural features we can reproduce here (dense only; no cross-encoder).
        # NOTE: joblib/pickle files are only safe to load if you created them yourself.
        self.rankers: dict = {}
        for f in sorted(Path(models_dir).glob("ltr_*.joblib")):
            blob = joblib.load(f)
            if all(c in self.pembs for c in blob["neural"]):
                self.rankers[blob["name"]] = blob

    @property
    def methods(self) -> list[str]:
        m = ["BM25"]
        if "dense_zs" in self.pembs:
            m += ["Dense (pretrained)", "Hybrid BM25+Dense (RRF)"]
        if "dense_ft" in self.pembs:
            m += ["Dense (fine-tuned)"]
        return m + list(self.rankers)

    def search(self, query: str, method: str, k: int = 10) -> pd.DataFrame:
        from .dense import DenseSpace
        spaces = {}
        for name, enc in self.encoders.items():
            qv = enc.encode_texts([query], show_progress=False)[0]
            spaces[name] = DenseSpace(self.pembs[name], self.indexes[name], {_QID: qv})
        fuse = ("dense_zs",) if "dense_zs" in spaces else ()
        pool, runs = build_pool([_QID], {_QID: query}, self.store, self.bm25_full, self.bm25_title,
                                spaces, fuse=fuse, n_retrieve=100, pool_size=50)

        if method == "BM25":
            res = runs["bm25"]
        elif method == "Dense (pretrained)":
            res = runs["dense_zs"]
        elif method == "Dense (fine-tuned)":
            res = runs["dense_ft"]
        elif method == "Hybrid BM25+Dense (RRF)":
            res = pool.assign(score=pool["rrf"])[["qid", "pid", "score"]]
        elif method in self.rankers:
            blob = self.rankers[method]
            feats = build_features(pool, self.store, {_QID: query}, blob["neural"])
            res = pool.assign(score=blob["ranker"].score(feats[blob["features"]]))[["qid", "pid", "score"]]
        else:
            raise ValueError(f"unknown method {method!r}")

        res = res.sort_values("score", ascending=False).head(k)
        idx = [self.store.pid2idx[int(p)] for p in res["pid"]]
        out = pd.DataFrame({
            "rank": np.arange(1, len(res) + 1),
            "product": self.store.df["product_name"].to_numpy()[idx],
            "class": self.store.product_class[idx],
            "score": res["score"].to_numpy().round(4),
        })
        return out
