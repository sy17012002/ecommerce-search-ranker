# Ablation: unjudged products count as Irrelevant; baseline is BM25 over the full catalogue

75 held-out test queries; pool size 50; seed 13.
NDCG uses exponential gain (Exact=3, Partial=1, Irrelevant=0 after 2^g-1). CI = bootstrap over queries; last column = paired bootstrap vs the baseline row.

| Method | n | NDCG@5 | NDCG@10 | 95% CI (NDCG@10) | MRR@10 | P(Exact)@10 | dNDCG@10 vs BM25 |
|---|---|---|---|---|---|---|---|
| BM25 (full corpus) | 75 | 0.665 | 0.664 | [0.595, 0.734] | 0.673 | 0.476 | - |
| BM25 (within pool) | 75 | 0.665 | 0.664 | [0.595, 0.734] | 0.673 | 0.476 | +0.000 [+0.000, +0.000] (p=1.000) |
| LambdaMART (lexical features) | 75 | 0.725 | 0.730 | [0.665, 0.792] | 0.713 | 0.516 | +0.066 [+0.039, +0.093] (p=0.000) |
| Oracle within pool (upper bound) | 75 | 0.920 | 0.906 | [0.862, 0.945] | 0.893 | 0.708 | +0.242 [+0.191, +0.294] (p=0.000) |
