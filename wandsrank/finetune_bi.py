"""Fine-tune a sentence-transformers bi-encoder on WANDS with a hand-written PyTorch loop.

Loss: InfoNCE / multiple-negatives-ranking with hard negatives.
For a batch of B (query, exact_product, irrelevant_product) triplets the logits are
    q @ [pos_1..pos_B, neg_1..neg_B]^T * scale
and the target for query i is column i. Columns that are actually relevant to
query i (same product appearing under another row) are masked out.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .sampling import build_triplet_pool, triplet_batches


def finetune_bi_encoder(
    prod,            # DataFrame with product_id, dense_text
    queries,         # DataFrame with query_id, query
    qrels: dict,
    train_qids,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    out_dir: str = "results/models/bi_ft",
    epochs: int = 2,
    batch_size: int = 32,
    rounds: int = 40,
    lr: float = 2e-5,
    scale: float = 20.0,
    max_seq_length: int = 128,
    device: str | None = None,
    seed: int = 0,
    max_steps: int | None = None,
):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import batch_to_device

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = max_seq_length
    dev = model.device

    ptext = dict(zip(prod["product_id"].astype(int), prod["dense_text"]))
    qtext = dict(zip(queries["query_id"].astype(int), queries["query"]))
    pools = build_triplet_pool(qrels, train_qids)
    if len(pools) < 2:
        raise ValueError("Need at least 2 training queries with Exact positives and Irrelevant negatives.")

    steps_per_round = math.ceil(len(pools) / batch_size)
    total = max_steps or epochs * rounds * steps_per_round
    warm = max(1, int(0.1 * total))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
    )

    preprocess = getattr(model, "preprocess", None) or model.tokenize

    def embed(texts):
        feats = batch_to_device(preprocess(list(texts)), dev)
        return F.normalize(model(feats)["sentence_embedding"], dim=-1)

    model.train()
    step, running = 0, []
    for ep in range(epochs):
        for batch in triplet_batches(pools, batch_size, rounds, rng):
            q = embed(qtext[b[0]] for b in batch)
            pos = embed(ptext[b[1]] for b in batch)
            neg = embed(ptext[b[2]] for b in batch)
            logits = (q @ torch.cat([pos, neg]).T) * scale

            col_pids = torch.tensor([b[1] for b in batch] + [b[2] for b in batch], device=dev)
            pos_pids = torch.tensor([b[1] for b in batch], device=dev)
            mask = col_pids[None, :] == pos_pids[:, None]
            mask[torch.arange(len(batch)), torch.arange(len(batch))] = False  # keep the true positive
            logits = logits.masked_fill(mask, -1e4)

            loss = F.cross_entropy(logits, torch.arange(len(batch), device=dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running.append(float(loss))
            if step % 50 == 0:
                print(f"[bi-encoder] epoch {ep + 1}/{epochs} step {step}/{total} "
                      f"loss {np.mean(running[-50:]):.4f}", flush=True)
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            break

    model.eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    print(f"[bi-encoder] saved fine-tuned model to {out_dir}", flush=True)
    return str(out_dir)
