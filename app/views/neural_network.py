import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from components.cards import cards
from components.charts import show
from components.data import predictor, scored_test
from src.preprocessing import transform

SHOWN = 30   # most neurons drawn per layer


def render():
    st.title("Neural Network")
    model, test = predictor().model, scored_test()
    h1, h2 = predictor().checkpoint["architecture"]["hidden_sizes"]
    drop = predictor().checkpoint["architecture"]["dropout"]
    params = sum(p.numel() for p in model.parameters())
    cards([("Architecture", f"30 → {h1} → {h2} → 1", "#22D3EE"),
           ("Trainable parameters", f"{params:,}", "#22D3EE"),
           ("Activations", "ReLU, then Sigmoid", "#10D6A0")])

    cards([("Input layer", "30 features", "#F1F5F9"), ("Hidden layer 1", f"{h1} neurons", "#22D3EE"),
           ("Hidden layer 2", f"{h2} neurons", "#22D3EE"), ("Dropout", f"{drop:.2f}", "#94A3B8"),
           ("Output layer", "1 neuron", "#F04452")])
    flagged = st.checkbox("Pick from flagged transactions", value=True)
    pool = test[test["risk_level"] == "High"] if flagged and (test["risk_level"] == "High").any() else test
    number = st.number_input("Transaction number", 0, len(pool) - 1, 0)
    row = pool.iloc[[number]]

    # real activations of this transaction, layer by layer
    x = torch.from_numpy(transform(row, predictor().scaler))
    values = [x]
    model.eval()
    with torch.no_grad():
        for layer in model.layers:
            x = layer(x)
            if isinstance(layer, (torch.nn.ReLU, torch.nn.Dropout)):
                values.append(x)
    values = [v[0].numpy() for v in values]
    values.append(np.array([row["fraud_probability"].iloc[0]]))

    names = ["Input (30)", f"Hidden 1 ({h1}, ReLU)", f"Hidden 2 ({h2}, ReLU)",
             f"Dropout (p={drop:.2f}, off now)", "Output (1)"]
    step = st.slider("Prediction flow: move from input to output", 1, 5, 5)
    fig, previous = go.Figure(), None
    for i, v in enumerate(values[:step]):
        picked = np.sort(np.argsort(np.abs(v))[::-1][:SHOWN])
        ys = np.linspace(1, -1, len(picked)) if len(picked) > 1 else np.array([0.0])
        if previous is not None:
            ex = [c for a in previous for b in ys for c in (i - 1, i, None)]
            ey = [c for a in previous for b in ys for c in (a, b, None)]
            fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(34,211,238,0.10)", width=1),
                            hoverinfo="skip")
        strength = np.abs(v[picked]) / (np.abs(v).max() or 1)
        fig.add_scatter(x=[i] * len(picked), y=ys, mode="markers", customdata=np.c_[picked, v[picked]],
                        marker=dict(size=12, color=strength, colorscale=[[0, "#1e293b"], [1, "#22D3EE"]], cmin=0, cmax=1),
                        hovertemplate="neuron %{customdata[0]}<br>value %{customdata[1]:.3f}<extra></extra>")
        fig.add_annotation(x=i, y=1.15, text=names[i], showarrow=False)
        previous = ys
    fig.update_layout(height=650, showlegend=False, xaxis=dict(visible=False, range=[-0.5, 4.5]),
                      yaxis=dict(visible=False, range=[-1.1, 1.25]))
    show(fig, "Actual model: the most active neurons for this transaction", key="panel_net")
    st.caption(f"Up to {SHOWN} neurons are drawn per layer. The output is the calibrated fraud "
               "probability. Lines show that layers are fully connected, not weight strength.")
    if step == 5:
        box = st.error if row["risk_level"].iloc[0] == "High" else st.success
        box(f"Fraud probability {values[-1][0]:.2%}: {row['prediction'].iloc[0]}")
    st.code(str(model))
