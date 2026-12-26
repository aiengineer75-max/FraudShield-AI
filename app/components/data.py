"""Cached loading. Restart the dashboard after retraining."""
import pandas as pd
import streamlit as st

from src.config import load_config, resolve
from src.data_loader import load_dataset
from src.predict import FraudPredictor


@st.cache_data(show_spinner="Loading dataset...")
def dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource
def predictor() -> FraudPredictor:
    return FraudPredictor()


@st.cache_data(show_spinner="Scoring unseen test transactions...")
def scored_test() -> pd.DataFrame:
    path = resolve(load_config()["data"]["processed_dir"]) / "test_raw.csv"
    return predictor().predict(pd.read_csv(path))
