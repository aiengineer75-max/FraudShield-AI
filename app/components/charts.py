import re

import streamlit as st

RED, GREEN, CYAN, AMBER, PURPLE = "#F04452", "#10D6A0", "#22D3EE", "#FBBF24", "#A78BFA"
RISK = {"Low": GREEN, "Medium": AMBER, "High": RED}
TYPE = {"Fraud": RED, "Legitimate": GREEN}
BADGE = {"Fraud": RED, "High": RED, "Flagged as likely fraud": RED, "Medium": AMBER,
         "Low": GREEN, "Legitimate": GREEN, "Likely legitimate": GREEN}


def show(fig, title, key=None):
    fig.update_layout(title=dict(text=title, font=dict(family="Space Grotesk", size=17)),
                      template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", color="#F1F5F9"), colorway=[CYAN, PURPLE, GREEN, RED],
                      margin=dict(l=20, r=20, t=75, b=20), legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)", automargin=True)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)", automargin=True)
    for trace in fig.data:
        if trace.name in TYPE:
            trace.marker.color = TYPE[trace.name]
    key = key or "panel_" + re.sub(r"\W+", "_", title)
    with st.container(key=key):
        st.plotly_chart(fig, theme=None, key=key + "_chart")


def badges(df):
    """Colour the status columns of a table."""
    columns = [c for c in ("risk_level", "prediction", "Status") if c in df]
    styled = df.style.map(lambda v: f"color:{BADGE.get(v, '#F1F5F9')}; background-color:{BADGE.get(v, '#111827')}22; "
                          "font-weight:600", subset=columns)
    formats = {"fraud_probability": "{:.2%}", "Amount": "{:,.2f}", "Time": "{:,.0f}"}
    return styled.format({k: v for k, v in formats.items() if k in df})
