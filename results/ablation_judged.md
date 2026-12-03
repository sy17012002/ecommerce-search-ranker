# Ablation: all methods rank the same candidate pool; unjudged products dropped; baseline is BM25 on that pool

75 held-out test queries; pool size 50; seed 13.
NDCG uses exponential gain (Exact=3, Partial=1, Irrelevant=0 after 2^g-1). CI = bootstrap over queries; last column = paired bootstrap vs the baseline row.

| Method | n | NDCG@5 | NDCG@10 | 95% CI (NDCG@10) | MRR@10 | P(Exact)@10 | dNDCG@10 vs BM25 |
|---|---|---|---|---|---|---|---|
| BM25 (within pool) | 75 | 0.743 | 0.747 | [0.686, 0.804] | 0.715 | 0.537 | - |
| LambdaMART (lexical features) | 75 | 0.752 | 0.756 | [0.691, 0.815] | 0.729 | 0.536 | +0.010 [-0.011, +0.028] (p=0.354) |
| Oracle within pool (upper bound) | 75 | 0.920 | 0.906 | [0.862, 0.945] | 0.893 | 0.708 | +0.159 [+0.120, +0.201] (p=0.000) |
