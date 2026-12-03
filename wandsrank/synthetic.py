"""Tiny synthetic dataset in the exact WANDS file format -- for tests / smoke runs ONLY.

Never report metrics from this data: the labels follow a hand-written rule.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = {"Chairs": "chair", "Tables": "table", "Sofas": "sofa", "Lamps": "lamp", "Rugs": "rug"}
COLORS = ["blue", "red", "green", "gray", "black", "white"]
MATERIALS = ["wood", "metal", "velvet", "leather", "fabric"]


def make_synthetic(out_dir, n_products: int = 800, n_queries: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prod = []
    for pid in range(n_products):
        cls = list(CLASSES)[rng.integers(len(CLASSES))]
        noun, color, mat = CLASSES[cls], COLORS[rng.integers(len(COLORS))], MATERIALS[rng.integers(len(MATERIALS))]
        prod.append(dict(
            product_id=pid, product_name=f"{color} {mat} {noun}", product_class=cls,
            **{"category hierarchy": f"Furniture / {cls}"},
            product_description=f"a lovely {color} {noun} made of {mat} , great for any room",
            product_features=f"Color:{color}|Material:{mat}",
            rating_count=int(rng.integers(0, 300)), average_rating=round(float(rng.uniform(1, 5)), 1),
            review_count=int(rng.integers(0, 100)),
        ))
    prod = pd.DataFrame(prod)

    qrows, lrows = [], []
    for qid in range(n_queries):
        cls = list(CLASSES)[rng.integers(len(CLASSES))]
        noun = CLASSES[cls]
        attr = COLORS[rng.integers(len(COLORS))] if rng.random() < 0.5 else MATERIALS[rng.integers(len(MATERIALS))]
        qrows.append(dict(query_id=qid, query=f"{attr} {noun}", query_class=cls))
        for pid in rng.choice(n_products, size=120, replace=False):
            r = prod.iloc[pid]
            same_cls = r["product_class"] == cls
            has_attr = attr in r["product_name"].split()
            label = "Exact" if (same_cls and has_attr) else "Partial" if same_cls else "Irrelevant"
            lrows.append(dict(query_id=qid, product_id=int(pid), label=label))
    queries = pd.DataFrame(qrows)
    labels = pd.DataFrame(lrows)
    labels.insert(0, "id", range(len(labels)))

    for name, df in (("product", prod), ("query", queries), ("label", labels)):
        df.to_csv(out / f"{name}.csv", sep="\t", index=False)
    return out
