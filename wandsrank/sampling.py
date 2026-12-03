"""Training-example sampling for fine-tuning (pure Python/numpy, unit-tested)."""
from __future__ import annotations

import numpy as np


def build_triplet_pool(qrels: dict, qids, neg_gain: int = 0) -> dict[int, tuple[list[int], list[int]]]:
    """qid -> (Exact product ids, hard-negative product ids).

    Hard negatives are products the human annotators judged Irrelevant for that
    query (they were shown to annotators, so they are plausible candidates).
    Queries lacking positives or negatives are dropped.
    """
    pools = {}
    for q in qids:
        j = qrels.get(int(q), {})
        pos = [p for p, g in j.items() if g >= 2]
        neg = [p for p, g in j.items() if g == neg_gain]
        if pos and neg:
            pools[int(q)] = (pos, neg)
    return pools


def triplet_batches(pools: dict, batch_size: int, rounds: int, rng: np.random.Generator):
    """Yield batches of (qid, pos_pid, neg_pid).

    Every batch contains each query at most once, so in-batch negatives are never
    other relevant products of the same query. Batches of size < 2 are skipped.
    """
    qids = list(pools.keys())
    for _ in range(rounds):
        order = [qids[i] for i in rng.permutation(len(qids))]
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            if len(chunk) < 2:
                continue
            batch = []
            for q in chunk:
                pos, neg = pools[q]
                batch.append((q, int(pos[rng.integers(len(pos))]), int(neg[rng.integers(len(neg))])))
            yield batch


def cross_encoder_pairs(qrels: dict, qids, rng: np.random.Generator, per_label: int = 30):
    """Shuffled list of (qid, pid, gain), capped at `per_label` pairs per (query, label)."""
    out = []
    for q in qids:
        by: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for p, g in qrels.get(int(q), {}).items():
            by[int(g)].append(int(p))
        for g, plist in by.items():
            if len(plist) > per_label:
                plist = [int(x) for x in rng.choice(plist, per_label, replace=False)]
            out += [(int(q), p, g) for p in plist]
    perm = rng.permutation(len(out))
    return [out[i] for i in perm]
