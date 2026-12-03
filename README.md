# WANDS Product Search Ranker

A two-stage search pipeline on Wayfair's WANDS dataset. BM25 retrieves candidates from the product catalogue. LightGBM LambdaMART reranks them using lexical and product features.

## Run

Install Python 3 and Git, then run these commands from the project directory:

```sh
python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/wayfair/WANDS.git data/wands-source
python run_pipeline.py --data-dir data/wands-source/dataset
```

The pipeline evaluates 75 held-out queries with NDCG@10, MRR and paired bootstrap confidence intervals. Read `results/ablation_all.md` for the evaluation that counts unjudged products as irrelevant and `results/ablation_judged.md` for the same-pool evaluation using human judgments.

To run the SQL analysis, use `python sql_analysis.py --data-dir data/wands-source/dataset`. To run the tests, use `python -m unittest discover -s tests`.

## Optional experiments

Install `requirements-experiments.txt` and run `python run_pipeline.py --experiments --data-dir data/wands-source/dataset --out-dir results/experiments` to include Logistic Regression, dense retrieval and cross-encoder reranking. The `train_bi_encoder.py` and `train_cross_encoder.py` scripts accept the same data path and save checkpoints that can be passed as `--ft-bi` and `--ft-ce`.

For the local demo, install Streamlit and run `python -m streamlit run app/streamlit_app.py`. Set **Data dir** to `data/wands-source/dataset` in the sidebar.
