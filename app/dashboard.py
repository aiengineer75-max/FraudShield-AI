"""FraudShield AI. Run from the project root: streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")

from components.sidebar import sidebar
from views import (experiments, fraud_detection, model_performance, neural_network,
                   overview, risk_analytics, transactions)

VIEWS = [("Overview", ":material/dashboard:", overview), ("Transactions", ":material/receipt_long:", transactions),
         ("Fraud Detection", ":material/gpp_maybe:", fraud_detection), ("Model Performance", ":material/monitoring:", model_performance),
         ("Neural Network", ":material/hub:", neural_network), ("Experiments", ":material/science:", experiments),
         ("Risk Analytics", ":material/crisis_alert:", risk_analytics)]
pages = [st.Page(m.render, title=t, icon=i, url_path=m.__name__.split(".")[-1], default=n == 0)
         for n, (t, i, m) in enumerate(VIEWS)]
current = st.navigation(pages, position="hidden")
sidebar(pages, current)
try:
    current.run()
except FileNotFoundError as error:
    st.error(f"{error}")
    st.info("Run preprocessing and training first.")
