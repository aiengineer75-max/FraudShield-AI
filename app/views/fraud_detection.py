import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import cards
from components.charts import RISK, badges, show
from components.data import predictor, scored_test
from src.data_loader import FEATURES
from src.preprocessing import transform


def details(row: pd.DataFrame):
    r = row.iloc[0]
    colour = RISK[r["risk_level"]]
    st.markdown(f'<div class="alert" style="--a:{colour}"><b>{r["prediction"]}</b><br>'
                f'The model estimates {r["fraud_probability"]:.2%} fraud probability. '
                f'High risk starts at {predictor().threshold:.2%}. This needs human review before any action.</div>',
                unsafe_allow_html=True)
    st.markdown(f"**Transaction:** amount {r['Amount']:,.2f}, {r['Time']:,.0f} seconds after the first record")
    cards([("Fraud probability", f"{r['fraud_probability']:.2%}", "#F04452"),
           ("Normal probability", f"{r['normal_probability']:.2%}", "#10D6A0"),
           ("Status", r["prediction"], "#22D3EE"),
           ("Risk level", r["risk_level"], RISK[r["risk_level"]])])
    t = 100 * predictor().threshold
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=100 * r["fraud_probability"],
        number={"suffix": "%", "valueformat": ".2f"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
        "threshold": {"value": t, "line": {"color": "#F1F5F9", "width": 3}}}))
    show(gauge.update_layout(height=280), "Risk score")
    z = pd.Series(transform(row, predictor().scaler)[0], index=FEATURES)
    top = z.loc[z.abs().nlargest(5).index]
    st.markdown("**Risk indicators: most unusual values** (standard deviations from training mean)")
    st.dataframe(top.round(2).rename("deviation"))
    st.caption("Unusual values are not an explanation of the model's decision.")


def render():
    st.title("Fraud Detection")
    st.caption(f"Model threshold: {predictor().threshold:.4f}")
    source = st.radio("Source", ["Sample from unseen test set", "Upload CSV"], horizontal=True)
    if source == "Upload CSV":
        upload = st.file_uploader("CSV with Time, V1 to V28 and Amount", type="csv")
        if not upload:
            return
        try:
            result = predictor().predict(pd.read_csv(upload))
        except ValueError as error:
            st.error(f"Invalid file: {error}")
            return
    else:
        result = scored_test()
        if st.checkbox("Show flagged transactions only"):
            result = result[result["risk_level"] == "High"]

    if result.empty:
        st.info("No transactions to show.")
        return
    number = st.number_input(f"Transaction number (0 to {len(result) - 1})", 0, len(result) - 1, 0)
    details(result.iloc[[number]])
    st.subheader("Batch results")
    st.write(result["risk_level"].value_counts().to_dict())
    columns = ["Time", "Amount", "fraud_probability", "prediction", "risk_level"]
    st.dataframe(badges(result[columns].head(1000)))
    st.download_button("Download all predictions", result.to_csv(index=False),
                       "predictions.csv", "text/csv")
