"""Fine-tune a cross-encoder on WANDS labels with a hand-written PyTorch loop.

Target = gain / 2  (Irrelevant 0.0, Partial 0.5, Exact 1.0), trained with
binary cross-entropy on the single output logit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .sampling import cross_encoder_pairs


def finetune_cross_encoder(
    prod,
    queries,
    qrels: dict,
    train_qids,
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    out_dir: str = "results/models/ce_ft",
    epochs: int = 1,
    batch_size: int = 32,
    lr: float = 2e-5,
    per_label: int = 30,
    max_length: int = 192,
    device: str | None = None,
    seed: int = 0,
    max_steps: int | None = None,
):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1).to(dev)

    ptext = dict(zip(prod["product_id"].astype(int), prod["dense_text"]))
    qtext = dict(zip(queries["query_id"].astype(int), queries["query"]))
    pairs = cross_encoder_pairs(qrels, train_qids, rng, per_label=per_label)
    n_batches = (len(pairs) + batch_size - 1) // batch_size
    total = max_steps or epochs * n_batches
    warm = max(1, int(0.1 * total))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    step, running = 0, []
    for ep in range(epochs):
        order = rng.permutation(len(pairs))
        for s in range(0, len(order), batch_size):
            chunk = [pairs[i] for i in order[s:s + batch_size]]
            enc = tok(
                [qtext[q] for q, _, _ in chunk], [ptext[p] for _, p, _ in chunk],
                truncation="only_second", max_length=max_length, padding=True, return_tensors="pt",
            ).to(dev)
            y = torch.tensor([g / 2.0 for _, _, g in chunk], dtype=torch.float32, device=dev)
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running.append(float(loss))
            if step % 50 == 0:
                print(f"[cross-encoder] epoch {ep + 1}/{epochs} step {step}/{total} "
                      f"loss {np.mean(running[-50:]):.4f}", flush=True)
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            break

    model.eval()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[cross-encoder] saved fine-tuned model to {out_dir}", flush=True)
    return str(out_dir)
