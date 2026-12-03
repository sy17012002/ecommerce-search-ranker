"""Cross-encoder scoring of (query, product) pairs."""
from __future__ import annotations

import numpy as np


class CrossScorer:
    def __init__(self, model_name_or_path: str, device: str | None = None,
                 max_length: int = 192, batch_size: int = 64):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name_or_path, max_length=max_length, device=device)
        self.batch_size = batch_size

    def score_pairs(self, queries, texts, show_progress: bool = True) -> np.ndarray:
        pairs = [[q, t] for q, t in zip(queries, texts)]
        out = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=show_progress)
        out = np.asarray(out, dtype=float)
        return out.reshape(len(pairs), -1)[:, 0]
