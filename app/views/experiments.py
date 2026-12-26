import mlflow
import pandas as pd
import plotly.express as px
import streamlit as st
from mlflow import MlflowClient

from components.charts import show
from src.config import load_config, resolve
from src.tracking import setup_mlflow


def render():
    st.title("MLflow Experiments")
    setup_mlflow()
    name = load_config()["mlflow"]["experiment_name"]
    st.link_button("Open MLflow UI", "http://127.0.0.1:5000")
    st.caption("Start it first: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=[name])
    if runs.empty:
        st.info("No runs yet.")
        return
    st.write(f"Experiment: **{name}**, {len(runs)} runs")
    keep = [c for c in runs if c.startswith(("params.", "metrics."))]
    table = runs[["tags.mlflow.runName", "status", "run_id"] + keep].copy()
    table["status"] = table["status"].map({"FINISHED": "✅ Finished", "FAILED": "❌ Failed",
                                           "RUNNING": "⏳ Running"}).fillna(table["status"])
    table = table.astype(object).where(table.notna(), "N/A").astype(str)
    table.columns = [c.split(".")[-1] for c in table.columns]
    st.dataframe(table, hide_index=True)
    metric = st.selectbox("Compare runs by", sorted(c for c in keep if c.startswith("metrics.")))
    show(px.bar(runs.dropna(subset=[metric]), x="tags.mlflow.runName", y=metric), "Run comparison")
    run_id = st.selectbox("Artifacts of run", runs["run_id"])
    try:
        client = MlflowClient()
        files = [f.path for top in client.list_artifacts(run_id)
                 for f in (client.list_artifacts(run_id, top.path) if top.is_dir else [top])]
        st.write(files or "No artifact files are available for this run here.")
    except Exception:
        st.info("Artifact files are stored on the training computer and are not available here.")

    reports = resolve(load_config()["paths"]["artifacts"]) / "reports"
    if (reports / "best_params.json").exists():
        st.subheader("Best Optuna hyperparameters")
        st.code((reports / "best_params.json").read_text(encoding="utf-8"), language="json")
    if (reports / "optuna_trials.csv").exists():
        trials = pd.read_csv(reports / "optuna_trials.csv")
        show(px.scatter(trials, x="number", y="value"), "Optuna trials (validation PR-AUC)")
