#!/usr/bin/env python
"""Step 3a: fine-tune the bi-encoder on the "ft" query split (use a GPU, e.g. free Colab T4).

    python train_bi_encoder.py --data-dir data/wands --out-dir results/models/bi_ft

Then:  python run_pipeline.py --ft-bi results/models/bi_ft ...
"""
import argparse

from wandsrank.data import (add_text_fields, eligible_queries, load_wands, make_splits, qrels_from_labels)
from wandsrank.finetune_bi import finetune_bi_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/wands")
    ap.add_argument("--out-dir", default="results/models/bi_ft")
    ap.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=40, help="triplets sampled per query per epoch")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-length", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=None, help="hard cap on optimizer steps (smoke runs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=13, help="MUST match run_pipeline.py --seed (same query split)")
    ap.add_argument("--min-judged", type=int, default=10, help="MUST match run_pipeline.py")
    a = ap.parse_args()

    prod, queries, labels = load_wands(a.data_dir)
    qrels = qrels_from_labels(labels)
    splits = make_splits(eligible_queries(queries, qrels, a.min_judged), a.seed)
    print({k: len(v) for k, v in splits.items()}, "-> fine-tuning on 'ft' only")
    finetune_bi_encoder(add_text_fields(prod), queries, qrels, splits["ft"], base_model=a.base_model,
                        out_dir=a.out_dir, epochs=a.epochs, batch_size=a.batch_size, rounds=a.rounds,
                        lr=a.lr, max_seq_length=a.max_seq_length, device=a.device, seed=a.seed,
                        max_steps=a.max_steps)


if __name__ == "__main__":
    main()
