import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.cards import cards
from components.charts import CYAN, RED, RISK, show
from components.charts import badges
from components.hero import hero
from components.data import dataset, scored_test
from src.eda import binned

import numpy as np


def render():
    st.title("Overview")
    df, test = dataset(), scored_test()
    hero(test)
    st.subheader("Dataset overview")
    fraud = int(df["Class"].sum())
    cards([("Total transactions", f"{len(df):,}", "#22D3EE"),
           ("Legitimate", f"{len(df) - fraud:,}", "#10D6A0"),
           ("Fraudulent", f"{fraud:,}", "#F04452")])
    cards([("Fraud percentage", f"{fraud / len(df):.3%}", "#22D3EE"),
           ("Total amount", f"{df['Amount'].sum():,.0f}", "#F1F5F9"),
           ("Average amount", f"{df['Amount'].mean():,.2f}", "#22D3EE")])
    st.caption("Totals use the raw dataset, including duplicates.")

    named = df.assign(Type=df["Class"].map({0: "Legitimate", 1: "Fraud"}),
                      Hour=(df["Time"] // 3600).astype(int))
    hourly = named.groupby("Hour").agg(Transactions=("Class", "size"), Fraud=("Class", "sum")).reset_index()
    left, right = st.columns(2)
    with left:
        donut = go.Figure(go.Pie(labels=["Legitimate", "Fraud"], values=[len(df) - fraud, fraud], hole=0.68,
                                 sort=False, marker_colors=["#10D6A0", RED], texttemplate="%{percent:.2%}",
                                 textposition="outside", hovertemplate="%{label}: %{value:,}<extra></extra>"))
        donut.add_annotation(text=f"{len(df):,}<br>transactions", showarrow=False, font_size=17)
        show(donut, "Fraud vs legitimate")
        unusual = hourly[hourly["Fraud"] > hourly["Fraud"].mean() + 2 * hourly["Fraud"].std()]
        volume = go.Figure(go.Scatter(x=hourly["Hour"], y=hourly["Transactions"], fill="tozeroy", name="Volume",
                                      line=dict(shape="spline", color=CYAN), fillcolor="rgba(34,211,238,0.15)"))
        volume.add_scatter(x=unusual["Hour"], y=unusual["Transactions"], mode="markers",
                           name="Unusual fraud count", marker=dict(color=RED, size=11))
        show(volume.update_layout(xaxis_title="Hour since first record"), "Transaction volume by hour")
        show(binned(df, np.log10(df["Amount"] + 1), 50, "", "log10(Amount + 1)"), "Amount distribution")
    with right:
        risk = test["risk_level"].value_counts().reset_index()
        show(px.bar(risk, x="risk_level", y="count", color="risk_level", log_y=True,
                    color_discrete_map=RISK), "Risk distribution (test set, log scale)")
        show(px.area(hourly, x="Hour", y="Fraud", color_discrete_sequence=[RED]), "Fraud transactions by hour")
        compare = named.groupby("Type")["Amount"].agg(["mean", "median"]).reset_index()
        st.caption("Red dots: fraud count more than 2 standard deviations above the hourly mean.")
        show(px.bar(compare, x="Type", y=["mean", "median"], barmode="group"), "Amount comparison")
    st.subheader("Recent transactions")
    st.dataframe(badges(named.nlargest(10, "Time")[["Time", "Amount", "Type"]].rename(columns={"Type": "Status"})), hide_index=True)
