"""Exploratory analysis. Run: python -m src.eda"""
import json

import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from src.config import load_config, resolve

COLORS = {0: "#22D3EE", 1: "#A855F7"}
NAMES = {0: "Legitimate", 1: "Fraud"}


def style(fig, title):
    return fig.update_layout(title=title, template="plotly_dark",
                             paper_bgcolor="#070B17", plot_bgcolor="#111830")


def overview(df: pd.DataFrame) -> dict:
    fraud = df[df["Class"] == 1]
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "fraud": len(fraud),
        "legitimate": len(df) - len(fraud),
        "fraud_percentage": round(100 * len(fraud) / len(df), 4),
        "total_amount": round(float(df["Amount"].sum()), 2),
        "average_amount": round(float(df["Amount"].mean()), 2),
        "average_fraud_amount": round(float(fraud["Amount"].mean()), 2),
        "median_fraud_amount": round(float(fraud["Amount"].median()), 2),
    }


def binned(df, values, bins, title, x_title):
    """Percentage of each class per bin, so the rare class stays visible."""
    edges = np.histogram_bin_edges(values, bins=bins)
    fig = go.Figure()
    for label in (0, 1):
        counts, _ = np.histogram(values[df["Class"] == label], bins=edges)
        fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=100 * counts / max(counts.sum(), 1),
                    name=NAMES[label], marker_color=COLORS[label], opacity=0.7)
    fig.update_layout(barmode="overlay", xaxis_title=x_title, yaxis_title="% of class")
    return style(fig, title)


def figures(df: pd.DataFrame) -> dict:
    counts = df["Class"].value_counts().sort_index()
    pie = px.pie(names=[NAMES[i] for i in counts.index], values=counts.values, hole=0.55,
                 color_discrete_sequence=[COLORS[i] for i in counts.index])

    amount = binned(df, np.log10(df["Amount"] + 1), 50,
                    "Transaction amount", "log10(Amount + 1)")
    time = binned(df, df["Time"] / 3600, 48,
                  "Transaction time", "Hours since first transaction")

    fraud_amount = px.histogram(df[df["Class"] == 1], x="Amount", nbins=50,
                                color_discrete_sequence=[COLORS[1]])

    corr = df.corr()
    heatmap = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=800)

    top = corr["Class"].drop("Class").abs().nlargest(6).index
    features = make_subplots(rows=2, cols=3, subplot_titles=list(top))
    for i, name in enumerate(top):
        edges = np.histogram_bin_edges(df[name], bins=60)
        for label in (0, 1):
            density, _ = np.histogram(df.loc[df["Class"] == label, name], edges, density=True)
            features.add_scatter(x=edges[:-1], y=density, name=NAMES[label],
                                 legendgroup=NAMES[label], showlegend=i == 0,
                                 line_color=COLORS[label], row=i // 3 + 1, col=i % 3 + 1)
    return {
        "class_distribution": style(pie, "Fraud vs legitimate"),
        "amount_distribution": amount,
        "time_distribution": time,
        "fraud_amounts": style(fraud_amount, "Fraud transaction amounts"),
        "correlation_heatmap": style(heatmap, "Feature correlation"),
        "feature_distributions": style(features, "Features most correlated with fraud"),
    }


def main() -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = load_config()
    path = resolve(config["data"]["raw_path"])
    if not path.exists():
        raise SystemExit(f"Dataset not found: {path}")
    df = pd.read_csv(path)   # raw file, so missing values and duplicates are reported

    base = resolve(config["paths"]["artifacts"])
    for folder in ("plots", "reports"):
        (base / folder).mkdir(parents=True, exist_ok=True)

    info = overview(df)
    (base / "reports" / "overview.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    df.describe().T.to_csv(base / "reports" / "statistics.csv")
    pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum()}).to_csv(
        base / "reports" / "columns.csv")

    for name, fig in figures(df).items():
        fig.write_html(base / "plots" / f"{name}.html", include_plotlyjs="cdn")

    plt.figure(figsize=(14, 11))
    sns.heatmap(df.corr(), cmap="coolwarm", center=0)
    plt.tight_layout()
    plt.savefig(base / "plots" / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(json.dumps(info, indent=2))
    print(f"Charts saved in {base / 'plots'}")


if __name__ == "__main__":
    main()
