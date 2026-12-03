"""Dense retrieval: sentence-transformers encoder + FAISS (numpy fallback)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class VectorIndex:
    """Inner-product index over L2-normalized vectors (== cosine similarity)."""

    def __init__(self, emb: np.ndarray):
        self.emb = np.ascontiguousarray(emb, dtype=np.float32)
        self._faiss = None
        try:
            import faiss
            idx = faiss.IndexFlatIP(self.emb.shape[1])
            idx.add(self.emb)
            self._faiss = idx
        except Exception:
            self._faiss = None

    def search(self, q: np.ndarray, k: int):
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = min(k, self.emb.shape[0])
        if self._faiss is not None:
            return self._faiss.search(q, k)
        sims = q @ self.emb.T
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-part, axis=1, kind="stable")
        return np.take_along_axis(part, order, axis=1), np.take_along_axis(idx, order, axis=1)


@dataclass
class DenseSpace:
    """Product embeddings + index + query embeddings (by query id) for one encoder."""
    pemb: np.ndarray
    index: VectorIndex
    qemb: dict

    def qvec(self, qid: int) -> np.ndarray:
        return self.qemb[int(qid)]


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")[-60:]


class DenseEncoder:
    def __init__(self, model_name: str, device: str | None = None, max_seq_length: int = 128,
                 batch_size: int = 64, cache_dir: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_seq_length = max_seq_length

    def encode_texts(self, texts, show_progress: bool = True) -> np.ndarray:
        return self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=show_progress,
        ).astype(np.float32)

    def encode_products(self, prod_df, tag: str | None = None) -> np.ndarray:
        """Encode `dense_text` of every product; cached on disk by model + size."""
        tag = tag or _slug(self.model_name)
        path = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"products_{tag}_{len(prod_df)}_{self.max_seq_length}.npy"
            if path.exists():
                return np.load(path)
        emb = self.encode_texts(prod_df["dense_text"].tolist())
        if path is not None:
            np.save(path, emb)
        return emb

    def encode_queries(self, qids, qtext: dict) -> dict:
        embs = self.encode_texts([qtext[int(q)] for q in qids], show_progress=False)
        return {int(q): embs[i] for i, q in enumerate(qids)}
