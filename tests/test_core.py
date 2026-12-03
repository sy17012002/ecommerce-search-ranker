"""Run with:  python -m unittest discover -s tests -v   (or pytest)

Covers the pure-Python pieces (tokenizer, metrics, BM25, sampling, splits, ranker) and an
end-to-end lexical pipeline run on a tiny synthetic dataset. Neural stages (sentence-transformers,
torch fine-tuning) are NOT exercised here because they need those packages and model downloads.
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wandsrank.bm25 import BM25Index  # noqa: E402
from wandsrank.data import eligible_queries, load_wands, make_splits, qrels_from_labels  # noqa: E402
from wandsrank.metrics import (bootstrap_ci, mrr_at_k, ndcg_at_k, paired_bootstrap,  # noqa: E402
                               per_query_metrics)
from wandsrank.ranker import Ranker, group_sizes  # noqa: E402
from wandsrank.sampling import build_triplet_pool, cross_encoder_pairs, triplet_batches  # noqa: E402
from wandsrank.sqlrun import run_all, split_blocks  # noqa: E402
from wandsrank.synthetic import make_synthetic  # noqa: E402
from wandsrank.text import stem, tokenize  # noqa: E402


class TestText(unittest.TestCase):
    def test_stem_and_tokenize(self):
        self.assertEqual(stem("chairs"), "chair")
        self.assertEqual(stem("benches"), "bench")
        self.assertEqual(stem("glasses"), "glass")
        self.assertEqual(stem("shelves"), "shelve")  # crude on purpose; consistent across query/doc
        self.assertEqual(stem("glass"), "glass")
        self.assertEqual(stem("cactus"), "cactus")
        self.assertEqual(tokenize("The Blue Accent-Chairs!"), ["blue", "accent", "chair"])


class TestMetrics(unittest.TestCase):
    def test_ndcg_known_value(self):
        # ranked gains [0,2,1], ideal {2,1,0}: dcg=3/log2(3)+1/2, idcg=3+1/log2(3)
        want = (3 / math.log2(3) + 0.5) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k([0, 2, 1], [2, 1, 0], 10), want, places=9)
        self.assertAlmostEqual(want, 0.65898, places=4)

    def test_ndcg_perfect_and_empty(self):
        self.assertAlmostEqual(ndcg_at_k([2, 1, 0], [0, 1, 2], 10), 1.0)
        self.assertTrue(math.isnan(ndcg_at_k([0, 0], [0, 0], 10)))

    def test_ideal_uses_all_judged_not_just_returned(self):
        # system returned only one Exact; 3 Exact exist -> NDCG must be < 1
        self.assertLess(ndcg_at_k([2], [2, 2, 2], 10), 1.0)

    def test_mrr(self):
        self.assertAlmostEqual(mrr_at_k([0, 0, 2], 10), 1 / 3)
        self.assertEqual(mrr_at_k([1, 1, 0], 10), 0.0)  # Partial does not count as Exact

    def test_per_query_metrics_and_missing_query(self):
        qrels = {1: {10: 2, 11: 1, 12: 0}, 2: {20: 2}}
        run = pd.DataFrame({"qid": [1, 1, 1], "pid": [12, 11, 10], "score": [3.0, 2.0, 1.0]})
        pq = per_query_metrics(run, qrels, [1, 2])
        self.assertLess(pq.loc[1, "ndcg10"], 1.0)
        self.assertEqual(pq.loc[2, "ndcg10"], 0.0)  # query with no results scores 0
        pq2 = per_query_metrics(run, qrels, [1], judged_only=True)
        self.assertTrue(pq2.loc[1, "ndcg10"] < 1.0)

    def test_tie_break_is_deterministic(self):
        qrels = {1: {5: 2, 6: 0}}
        run = pd.DataFrame({"qid": [1, 1], "pid": [6, 5], "score": [1.0, 1.0]})
        a = per_query_metrics(run, qrels, [1]).loc[1, "ndcg10"]
        b = per_query_metrics(run.iloc[::-1], qrels, [1]).loc[1, "ndcg10"]
        self.assertEqual(a, b)

    def test_bootstrap(self):
        v = np.random.default_rng(0).uniform(0, 1, 200)
        lo, hi = bootstrap_ci(v, 500)
        self.assertLess(lo, v.mean())
        self.assertGreater(hi, v.mean())
        d, dlo, dhi, p = paired_bootstrap(v + 0.1, v, 500)
        self.assertAlmostEqual(d, 0.1, places=6)
        self.assertLess(p, 0.01)


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.docs = [["red", "chair"], ["blue", "table"], ["red", "red", "lamp", "lamp", "lamp"]]
        self.idx = BM25Index(self.docs)

    def test_matches_formula(self):
        n, df, dl, avgdl, k1, b = 3, 1, 2, 3.0, 1.2, 0.75
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        want = idf * 1 * (k1 + 1) / (1 + k1 * (1 - b + b * dl / avgdl))
        self.assertAlmostEqual(self.idx.score(["chair"])[0], want, places=9)

    def test_ranking_and_oov(self):
        self.assertEqual(self.idx.top_k(["table"], 3)[0][0], 1)
        self.assertEqual(self.idx.score(["zzz"]).sum(), 0.0)
        self.assertEqual(len(self.idx.top_k(["zzz"], 3)[0]), 0)

    def test_repeated_query_terms_do_not_double_count(self):
        self.assertTrue(np.allclose(self.idx.score(["chair", "chair"]), self.idx.score(["chair"])))


class TestSplitsAndSampling(unittest.TestCase):
    def test_splits_disjoint_complete_deterministic(self):
        ids = list(range(100))
        s1, s2 = make_splits(ids, seed=3), make_splits(ids, seed=3)
        all_ids = np.concatenate(list(s1.values()))
        self.assertEqual(sorted(all_ids.tolist()), ids)
        self.assertEqual(len(set(all_ids.tolist())), 100)
        for k in s1:
            self.assertTrue(np.array_equal(s1[k], s2[k]))

    def test_triplets_unique_queries_and_correct_labels(self):
        rng = np.random.default_rng(0)
        qrels = {q: {q * 100 + i: (2 if i < 3 else 0) for i in range(8)} for q in range(10)}
        pools = build_triplet_pool(qrels, range(10))
        n = 0
        for batch in triplet_batches(pools, 4, 3, rng):
            self.assertEqual(len({b[0] for b in batch}), len(batch))
            for q, pos, neg in batch:
                self.assertEqual(qrels[q][pos], 2)
                self.assertEqual(qrels[q][neg], 0)
            n += 1
        self.assertGreater(n, 0)

    def test_pool_drops_queries_without_negatives(self):
        self.assertEqual(build_triplet_pool({1: {1: 2}, 2: {1: 2, 2: 0}}, [1, 2]).keys(), {2})

    def test_cross_encoder_pairs_capped(self):
        rng = np.random.default_rng(0)
        qrels = {1: {i: 1 for i in range(100)}}
        self.assertEqual(len(cross_encoder_pairs(qrels, [1], rng, per_label=30)), 30)


class TestRanker(unittest.TestCase):
    def test_group_sizes(self):
        self.assertEqual(group_sizes([1, 1, 2, 2, 2, 5]).tolist(), [2, 3, 1])

    def test_rankers_learn_signal(self):
        rng = np.random.default_rng(0)
        n = 600
        X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
        y = np.clip(np.round(X["a"] + 0.3 * rng.normal(size=n) + 1), 0, 2).astype(int)
        g = np.full(n // 20, 20)
        for kind in ("logreg", "hgb", "lgbm"):
            r = Ranker(kind, seed=0).fit(X, y, g)
            self.assertGreater(np.corrcoef(r.score(X), X["a"])[0, 1], 0.5, kind)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "data"
        cls.out = Path(cls.tmp.name) / "out"
        make_synthetic(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_loader(self):
        prod, queries, labels = load_wands(self.data)
        self.assertEqual(set(labels["label"]), {"Exact", "Partial", "Irrelevant"})
        qrels = qrels_from_labels(labels)
        self.assertGreater(len(eligible_queries(queries, qrels)), 50)

    def test_02_sql(self):
        prod, queries, labels = load_wands(self.data)
        sql = ROOT / "sql" / "analysis.sql"
        self.assertGreaterEqual(len(split_blocks(sql.read_text())), 8)
        res = run_all(prod, queries, labels, str(sql), echo=False)
        self.assertEqual(int(res["label_distribution"]["n"].sum()), len(labels))

    def test_03_pipeline_and_search(self):
        import run_pipeline
        argv = ["run_pipeline.py", "--data-dir", str(self.data), "--out-dir", str(self.out),
                "--no-dense", "--no-ce", "--n-boot", "50", "--pool-size", "30"]
        old = sys.argv
        sys.argv = argv
        try:
            run_pipeline.main()
        finally:
            sys.argv = old
        for f in ("ablation_all.md", "ablation_judged.md", "error_analysis.md", "run_summary.json",
                  "per_query_ndcg10_all.csv", "per_query_ndcg10_judged.csv"):
            self.assertTrue((self.out / f).exists(), f)
        s = pd.read_csv(self.out / "ablation_all.csv").set_index("method")
        self.assertGreater(s.loc["BM25 (full corpus)", "ndcg10"], 0.1)
        # The oracle is an upper bound on every method that ranks the same pool, in BOTH tables.
        # (Regression test: the judged-only table once compared pool rankers to a deeper full-corpus run.)
        for table in ("ablation_all.csv", "ablation_judged.csv"):
            t = pd.read_csv(self.out / table).set_index("method")
            cap = t.loc["Oracle within pool (upper bound)", "ndcg10"] + 1e-9
            for name in t.index:
                if "full corpus" not in name:
                    self.assertLessEqual(t.loc[name, "ndcg10"], cap, f"{table}: {name}")
        self.assertNotIn("BM25 (full corpus)", pd.read_csv(self.out / "ablation_judged.csv")["method"].tolist())

        from wandsrank.search import SearchEngine
        eng = SearchEngine(str(self.data), models_dir=str(self.out / "models"), cache_dir=str(self.out / "cache"))
        self.assertIn("BM25", eng.methods)
        top = eng.search("blue chair", "BM25", 5)
        self.assertIn("chair", top.iloc[0]["product"])
        for m in eng.methods:
            self.assertEqual(len(eng.search("blue chair", m, 5)), 5, m)


class _FakeEncoder:
    """Dependency-free stand-in for DenseEncoder (hashed bag-of-words). Tests the wiring only."""

    def __init__(self, model_name, device=None, max_seq_length=128, batch_size=64, cache_dir=None):
        self.model_name, self.dim = model_name, 64
        self.offset = zlib_crc(model_name) % 7  # fine-tuned "model" embeds slightly differently

    def encode_texts(self, texts, show_progress=True):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, (zlib_crc(tok) + self.offset) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n > 0, n, 1.0)

    def encode_products(self, prod_df, tag=None):
        return self.encode_texts(prod_df["dense_text"].tolist())

    def encode_queries(self, qids, qtext):
        e = self.encode_texts([qtext[int(q)] for q in qids])
        return {int(q): e[i] for i, q in enumerate(qids)}


class _FakeCrossScorer:
    def __init__(self, model_name_or_path, device=None, max_length=192, batch_size=64):
        self.bias = (zlib_crc(model_name_or_path) % 5) * 0.01

    def score_pairs(self, queries, texts, show_progress=True):
        return np.array([
            len(set(tokenize(q)) & set(tokenize(t))) / max(len(set(tokenize(q))), 1) + self.bias
            for q, t in zip(queries, texts)
        ])


def zlib_crc(s):
    import zlib
    return zlib.crc32(str(s).encode())


class TestNeuralWiring(unittest.TestCase):
    """Runs the dense / cross-encoder / fine-tuned branches of the pipeline with fake models.

    This verifies fusion, column plumbing, feature sets, tables and the search engine -- NOT the
    quality of real sentence-transformers models or the torch fine-tuning loops.
    """

    def test_pipeline_with_fake_neural_models(self):
        from unittest import mock

        import run_pipeline
        import wandsrank.crossenc
        import wandsrank.dense
        from wandsrank.search import SearchEngine

        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            make_synthetic(data)
            argv = ["run_pipeline.py", "--data-dir", str(data), "--out-dir", str(out), "--n-boot", "50",
                    "--pool-size", "30", "--ft-bi", "fake_bi_ft", "--ft-ce", "fake_ce_ft"]
            old = sys.argv
            sys.argv = argv
            try:
                with mock.patch.object(wandsrank.dense, "DenseEncoder", _FakeEncoder), \
                        mock.patch.object(wandsrank.crossenc, "CrossScorer", _FakeCrossScorer):
                    run_pipeline.main()
                    eng = SearchEngine(str(data), models_dir=str(out / "models"), cache_dir=str(out / "cache"),
                                       dense_model="fake_zs", ft_model="fake_bi_ft")
            finally:
                sys.argv = old

            names = pd.read_csv(out / "ablation_all.csv")["method"].tolist()
            for want in ("Dense, pretrained (full corpus)", "Dense, fine-tuned (full corpus)",
                         "Hybrid BM25+Dense, RRF (pool order)", "Cross-encoder, pretrained (rerank pool)",
                         "Cross-encoder, fine-tuned (rerank pool)"):
                self.assertIn(want, names)
            self.assertTrue(any("+ fine-tuned neural" in n for n in names))
            self.assertTrue(any("+ all neural signals" in n for n in names))
            for table in ("ablation_all.csv", "ablation_judged.csv"):
                t = pd.read_csv(out / table).set_index("method")
                cap = t.loc["Oracle within pool (upper bound)", "ndcg10"] + 1e-9
                for n in t.index:
                    if "full corpus" not in n:
                        self.assertLessEqual(t.loc[n, "ndcg10"], cap, f"{table}: {n}")

            self.assertIn("Hybrid BM25+Dense (RRF)", eng.methods)
            self.assertIn("Dense (fine-tuned)", eng.methods)
            self.assertTrue(any("pretrained dense" in m for m in eng.methods))
            for m in eng.methods:
                self.assertEqual(len(eng.search("blue chair", m, 5)), 5, m)


if __name__ == "__main__":
    unittest.main()
