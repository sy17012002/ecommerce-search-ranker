"""Side-by-side ranker comparison.

    streamlit run app/streamlit_app.py

Run `python run_pipeline.py` first so results/models/ exists. BM25 and the lexical rankers work
without any neural model; set the dense model fields in the sidebar to add dense / hybrid / LTR+dense.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from wandsrank.search import SearchEngine  # noqa: E402

st.set_page_config(page_title="WANDS ranker comparison", layout="wide")
st.title("WANDS product search: compare rankers")

with st.sidebar:
    data_dir = st.text_input("Data dir", "data/wands")
    models_dir = st.text_input("Rankers dir", "results/models")
    dense_model = st.text_input("Pretrained dense model (optional)", "")
    ft_model = st.text_input("Fine-tuned dense model path (optional)", "")
    k = st.slider("Results per ranker", 5, 20, 10)


@st.cache_resource(show_spinner="Building indices (first run takes a minute)...")
def load_engine(data_dir, models_dir, dense_model, ft_model):
    return SearchEngine(data_dir, models_dir=models_dir, dense_model=dense_model or None,
                        ft_model=ft_model or None)


engine = load_engine(data_dir, models_dir, dense_model, ft_model)
query = st.text_input("Query", "mid century accent chair")
chosen = st.multiselect("Rankers", engine.methods, default=engine.methods[:3])

if query and chosen:
    cols = st.columns(len(chosen))
    for col, method in zip(cols, chosen):
        with col:
            st.subheader(method)
            st.dataframe(engine.search(query, method, k), hide_index=True, use_container_width=True)
