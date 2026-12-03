#!/usr/bin/env python
"""Step 2: retrieval + ranking ablation on WANDS.

    python run_pipeline.py                                           # BM25 + LambdaMART
    python run_pipeline.py --experiments --out-dir results/experiments
    python run_pipeline.py --data-dir data/wands --ft-bi results/models/bi_ft --ft-ce results/models/ce_ft

Stages (each adds one capability and gets its own row in the ablation table):
  BM25 -> dense retrieval -> hybrid (RRF) -> cross-encoder rerank
       -> LogReg / LambdaMART over engineered + neural features -> fine-tuned encoders
All rows are evaluated on the same held-out test queries (queries are split, never rows).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wandsrank.bm25 import BM25Index
from wandsrank.data import (add_text_fields, eligible_queries, limit_per_split, load_wands,
                            make_splits, qrels_from_labels)
from wandsrank.errors import write_error_analysis
from wandsrank.evaluation import evaluate_methods, pretty_table, run_from_rows, to_markdown
from wandsrank.features import NEURAL_COLUMNS, ProductStore, build_features, feature_names
from wandsrank.metrics import per_query_metrics
from wandsrank.pool import build_pool
from wandsrank.ranker import Ranker, group_sizes, lightgbm_available

BASELINE = "BM25 (full corpus)"
BASELINE_POOL = "BM25 (within pool)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_").lower()[:60]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/wands")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--min-judged", type=int, default=10, help="drop queries with fewer judged products")
    ap.add_argument("--max-queries-per-split", type=int, default=None, help="cap queries per split (quick runs)")
    ap.add_argument("--n-retrieve", type=int, default=100, help="candidates per retriever")
    ap.add_argument("--pool-size", type=int, default=50, help="size of the rerank pool after fusion")
    ap.add_argument("--experiments", action="store_true", help="include neural models and logistic regression")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-ce", action="store_true")
    ap.add_argument("--dense-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--ce-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--ft-bi", default=None, help="path to fine-tuned bi-encoder (train_bi_encoder.py)")
    ap.add_argument("--ft-ce", default=None, help="path to fine-tuned cross-encoder (train_cross_encoder.py)")
    ap.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto)")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.experiments = args.experiments or bool(args.ft_bi or args.ft_ce)
    args.no_dense = args.no_dense or not args.experiments
    args.no_ce = args.no_ce or not args.experiments
    return args


def main():
    args = parse_args()
    out = Path(args.out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data
    log("loading data from", args.data_dir)
    prod, queries, labels = load_wands(args.data_dir)
    qrels = qrels_from_labels(labels)
    qtext = dict(zip(queries["query_id"].astype(int), queries["query"]))
    elig = eligible_queries(queries, qrels, args.min_judged)
    splits = limit_per_split(make_splits(elig, args.seed), args.max_queries_per_split)
    eval_q = np.concatenate([splits["ltr"], splits["val"], splits["test"]])
    log(f"{len(prod)} products, {len(elig)}/{len(queries)} eligible queries; splits: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

    store = ProductStore(add_text_fields(prod))
    log("building BM25 indices")
    bm25_full = BM25Index(store.full_tok)
    bm25_title = BM25Index(store.title_tok)

    # ---------------------------------------------------------------- dense
    spaces = {}
    if args.no_dense:
        if args.ft_bi:
            log("WARNING: --ft-bi ignored because --no-dense was given")
    else:
        from wandsrank.dense import DenseEncoder, DenseSpace, VectorIndex

        def make_space(model_name):
            log("encoding with", model_name)
            enc = DenseEncoder(model_name, device=args.device, cache_dir=out / "cache")
            pemb = enc.encode_products(store.df)
            return DenseSpace(pemb, VectorIndex(pemb), enc.encode_queries(eval_q, qtext))

        spaces["dense_zs"] = make_space(args.dense_model)
        if args.ft_bi:
            spaces["dense_ft"] = make_space(args.ft_bi)

    # ---------------------------------------------------------------- pool
    log(f"building candidate pools (retrieve {args.n_retrieve} per retriever, pool {args.pool_size})")
    pool, runs = build_pool(eval_q, qtext, store, bm25_full, bm25_title, spaces,
                            fuse=("dense_zs",), n_retrieve=args.n_retrieve, pool_size=args.pool_size)
    pool["gain"] = np.fromiter(
        (qrels.get(int(q), {}).get(int(p), 0) for q, p in zip(pool["qid"], pool["pid"])), dtype=int, count=len(pool))

    # ---------------------------------------------------------------- cross-encoder
    if not args.no_ce:
        from wandsrank.crossenc import CrossScorer
        texts = store.df["dense_text"].to_numpy()
        idxs = [store.pid2idx[int(p)] for p in pool["pid"]]
        qs, ds = [qtext[int(q)] for q in pool["qid"]], texts[idxs]
        fingerprint = f"{len(pool)}_{int(pool['pid'].sum())}"

        def ce_scores(model_name):
            cache = out / "cache" / f"ce_{slug(model_name)}_{fingerprint}.npy"
            if cache.exists():
                return np.load(cache)
            log("cross-encoder scoring", len(pool), "pairs with", model_name)
            s = CrossScorer(model_name, device=args.device).score_pairs(qs, ds)
            np.save(cache, s)
            return s

        pool["ce_zs"] = ce_scores(args.ce_model)
        if args.ft_ce:
            pool["ce_ft"] = ce_scores(args.ft_ce)
    elif args.ft_ce:
        log("WARNING: --ft-ce ignored because --no-ce was given")

    # ---------------------------------------------------------------- features
    neural_all = [c for c in NEURAL_COLUMNS if c in pool.columns]
    log("building features; neural signals:", neural_all or "none")
    feats = build_features(pool, store, qtext, neural_all)
    m = {n: pool["qid"].isin(splits[n]).to_numpy() for n in ("ltr", "val", "test")}

    pre = [c for c in ("dense_zs", "ce_zs") if c in pool.columns]
    ft = [c for c in ("dense_ft", "ce_ft") if c in pool.columns]
    specs = [("lexical features", "lgbm", [])]
    if args.experiments:
        specs.insert(0, ("lexical features", "logreg", []))
    if "dense_zs" in pool.columns:
        specs.append(("+ pretrained dense", "lgbm", ["dense_zs"]))
    if "ce_zs" in pool.columns:
        specs.append(("+ pretrained dense & CE", "lgbm", pre))
        specs.append(("+ pretrained dense & CE", "logreg", pre))
    if ft:
        specs.append(("+ fine-tuned neural", "lgbm", ft))
        if pre:
            specs.append(("+ all neural signals", "lgbm", pre + ft))

    if not lightgbm_available():
        log("NOTE: lightgbm not installed -> 'LambdaMART' rows use the sklearn pointwise GBDT fallback "
            "(rows are labelled GBDT-pointwise). `pip install lightgbm` for the real LambdaMART objective.")

    fitted = OrderedDict()
    for suffix, kind, neural in specs:
        cols = feature_names(neural)
        r = Ranker(kind, seed=args.seed)
        r.fit(feats.loc[m["ltr"], cols], pool.loc[m["ltr"], "gain"], group_sizes(pool.loc[m["ltr"], "qid"]),
              feats.loc[m["val"], cols], pool.loc[m["val"], "gain"], group_sizes(pool.loc[m["val"], "qid"]))
        name = f"{r.label} ({suffix})"
        fitted[name] = (r, cols, neural)
        log("trained", name, f"({len(cols)} features)")

    # ---------------------------------------------------------------- evaluate
    test_q = splits["test"]
    tp = pool[m["test"]]

    # Rows scored over the WHOLE catalogue (retrieval quality). Each retriever returns its own top-n_retrieve.
    full_rows = OrderedDict()
    full_rows[BASELINE] = runs["bm25"][runs["bm25"]["qid"].isin(test_q)]
    if "dense_zs" in runs:
        full_rows["Dense, pretrained (full corpus)"] = runs["dense_zs"][runs["dense_zs"]["qid"].isin(test_q)]
    if "dense_ft" in runs:
        full_rows["Dense, fine-tuned (full corpus)"] = runs["dense_ft"][runs["dense_ft"]["qid"].isin(test_q)]

    # Rows that all rank the SAME candidate pool (pure ranking quality, identical candidates).
    pool_rows = OrderedDict()
    pool_rows[BASELINE_POOL] = run_from_rows(tp, tp["bm25_full"])
    if "dense_zs" in pool.columns:
        pool_rows["Dense, pretrained (within pool)"] = run_from_rows(tp, tp["dense_zs"])
        pool_rows["Hybrid BM25+Dense, RRF (pool order)"] = run_from_rows(tp, tp["rrf"])
    if "dense_ft" in pool.columns:
        pool_rows["Dense, fine-tuned (within pool)"] = run_from_rows(tp, tp["dense_ft"])
    if "ce_zs" in pool.columns:
        pool_rows["Cross-encoder, pretrained (rerank pool)"] = run_from_rows(tp, tp["ce_zs"])
    if "ce_ft" in pool.columns:
        pool_rows["Cross-encoder, fine-tuned (rerank pool)"] = run_from_rows(tp, tp["ce_ft"])

    val_scores = {}
    vp = pool[m["val"]]
    for name, (r, cols, _) in fitted.items():
        pool_rows[name] = run_from_rows(tp, r.score(feats.loc[m["test"], cols]))
        vrun = run_from_rows(vp, r.score(feats.loc[m["val"], cols]))
        val_scores[name] = float(np.nanmean(per_query_metrics(vrun, qrels, splits["val"])["ndcg10"]))
    pool_rows["Oracle within pool (upper bound)"] = run_from_rows(tp, tp["gain"])

    methods = OrderedDict(list(full_rows.items()) + list(pool_rows.items()))  # used for error analysis
    modes = {
        # main table: real-world view. Unjudged products count as Irrelevant. Baseline = plain BM25 over the catalogue.
        "all": (methods, BASELINE, False,
                "unjudged products count as Irrelevant; baseline is BM25 over the full catalogue"),
        # robustness table: every method ranks the identical pool and unjudged pool items are dropped, so
        # the result does not depend on which products annotators happened to see.
        "judged": (pool_rows, BASELINE_POOL, True,
                   "all methods rank the same candidate pool; unjudged products dropped; baseline is BM25 on that pool"),
    }
    for mode, (rows, base_name, judged_only, desc) in modes.items():
        summary, wide = evaluate_methods(rows, qrels, test_q, base_name, judged_only=judged_only, n_boot=args.n_boot)
        pretty = pretty_table(summary)
        header = (
            f"# Ablation: {desc}\n\n"
            f"{len(test_q)} held-out test queries; pool size {args.pool_size}; seed {args.seed}.\n"
            f"NDCG uses exponential gain (Exact=3, Partial=1, Irrelevant=0 after 2^g-1). "
            f"CI = bootstrap over queries; last column = paired bootstrap vs the baseline row.\n\n"
        )
        (out / f"ablation_{mode}.md").write_text(header + to_markdown(pretty, "{:.3f}") + "\n")
        summary.to_csv(out / f"ablation_{mode}.csv", index=False)
        wide.to_csv(out / f"per_query_ndcg10_{mode}.csv")
        print(f"\n===== ablation ({mode}) =====")
        print(pretty.to_string(index=False))

    # ---------------------------------------------------------------- diagnostics
    best = max(val_scores, key=val_scores.get)  # chosen on VAL, never on test
    log("best ranker by validation NDCG@10:", best, f"({val_scores[best]:.4f})")
    pq_best = per_query_metrics(methods[best], qrels, test_q)["ndcg10"]
    pq_base = per_query_metrics(methods[BASELINE], qrels, test_q)["ndcg10"]
    write_error_analysis(out / "error_analysis.md", best, methods[best], methods[BASELINE],
                         pq_best, pq_base, qtext, qrels, store)
    imp = fitted[best][0].importance()
    if imp is not None:
        imp.to_csv(out / "feature_importance.csv", index=False)

    for name, (r, cols, neural) in fitted.items():
        joblib.dump({"name": name, "ranker": r, "features": cols, "neural": neural},
                    out / "models" / f"ltr_{slug(name)}.joblib")

    exact_total = {q: sum(1 for g in qrels[q].values() if g >= 2) for q in test_q}
    in_pool = tp[tp["gain"] >= 2].groupby("qid").size()
    recall = np.mean([in_pool.get(q, 0) / exact_total[q] for q in test_q])
    stats = {
        "n_queries": {k: int(len(v)) for k, v in splits.items()},
        "pool_size": args.pool_size,
        "exact_recall_of_pool_test": float(recall),
        "val_ndcg10": val_scores,
        "best_by_val": best,
        "ranker_backend": "lightgbm" if lightgbm_available() else "sklearn-hgb-fallback",
        "neural_signals": neural_all,
        "args": vars(args),
    }
    (out / "run_summary.json").write_text(json.dumps(stats, indent=2, default=str))
    log(f"done. Exact-match recall of the rerank pool on test: {recall:.3f}. Outputs in {out}/")


if __name__ == "__main__":
    main()
