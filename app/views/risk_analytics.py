import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from components.cards import cards
from components.charts import RISK, badges, show
from components.data import scored_test


def render():
    st.title("Risk Analytics")
    df = scored_test().copy()
    st.caption("All figures use the unseen test set and the trained model's probabilities.")
    counts = df["risk_level"].value_counts()
    cards([(f"{level} risk", f"{counts.get(level, 0):,}", colour) for level, colour in RISK.items()])

    df["amount_band"] = pd.cut(df["Amount"], [-1, 10, 50, 200, 1000, np.inf],
                               labels=["0-10", "10-50", "50-200", "200-1000", "1000+"]).astype(str)
    df["hour"] = (df["Time"] // 3600 % 24).astype(int)
    bands = {"amount_band": ["0-10", "10-50", "50-200", "200-1000", "1000+"]}
    left, right = st.columns(2)
    with left:
        show(px.histogram(df, x="fraud_probability", nbins=50, log_y=True),
             "Fraud probability distribution (log scale)")
        risky = df[df["risk_level"] != "Low"]
        show(px.histogram(risky, x="amount_band", color="risk_level", color_discrete_map=RISK,
                          category_orders=bands), "Medium and high risk by amount")
    with right:
        rate = df.groupby("hour")["Class"].mean().mul(100).reset_index(name="fraud %")
        show(px.bar(rate, x="hour", y="fraud %"), "Actual fraud rate by 24-hour block")
        show(px.density_heatmap(df, x="hour", y="amount_band", z="fraud_probability", histfunc="avg",
                                nbinsx=24, category_orders=bands), "Average risk: time and amount")
    by_level = df.groupby("risk_level")["Class"].mean().mul(100).reset_index(name="actual fraud %")
    show(px.bar(by_level, x="risk_level", y="actual fraud %", color="risk_level", color_discrete_map=RISK,
                text_auto=".2f", category_orders={"risk_level": list(RISK)}), "Actual fraud rate by risk level")
    st.subheader("High-value risky transactions")
    st.dataframe(badges(risky.nlargest(20, "Amount")[["Time", "Amount", "fraud_probability", "risk_level", "Class"]]))
    st.caption("Time is measured from the first record, so the hour blocks are not clock times.")
