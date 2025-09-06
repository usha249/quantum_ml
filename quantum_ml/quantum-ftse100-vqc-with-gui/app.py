import Streamlit as st
import json
import pandas as pd
from src.main import cmd_download, cmd_featurize, cmd_train
from src.utils import project_path

st.set_page_config(page_title="Quantum ML: FTSE 100", layout="wide")
st.title("📈 Quantum ML: FTSE 100 Classifier (VQC)")

st.sidebar.header("Controls")
epochs = st.sidebar.slider("Epochs", 5, 50, 10)
batch_size = st.sidebar.slider("Batch Size", 16, 128, 64)
horizon = st.sidebar.slider("Horizon (days ahead)", 1, 10, 5)

if st.sidebar.button("Run Pipeline"):
    st.info("Running pipeline...")
    try:
        cmd_download(type("args", (), {"ticker":"^FTSE", "start":"2010-01-01"})())
    except Exception as e:
        st.warning(f"Download failed ({e}), using sample data.")
    cmd_featurize(type("args", (), {"horizon": horizon})())
    cmd_train(type("args", (), {"epochs": epochs, "batch_size": batch_size})())
    st.success("Pipeline completed.")

st.subheader("Latest Report")
try:
    with open(project_path("src", "data", "report.json")) as f:
        report = json.load(f)
    st.json(report)
except FileNotFoundError:
    st.warning("No report yet. Run the pipeline first.")

st.markdown("---")
st.caption("Built with Streamlit + PennyLane + scikit-learn")
