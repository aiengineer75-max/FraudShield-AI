"""Metrics and charts. Run: python -m src.evaluate (re-checks the saved model)"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import load_config, resolve


def best_threshold(y, p) -> float:
    """Threshold with the highest F1. Call this on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def metrics(y, p, threshold) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def save_report(y, p, threshold, history: pd.DataFrame) -> dict:
    base = resolve(load_config()["paths"]["artifacts"])
    for folder in ("plots", "metrics"):
        (base / folder).mkdir(parents=True, exist_ok=True)

    result = metrics(y, p, threshold)
    (base / "metrics" / "test_metrics.json").write_text(
        json.dumps({**result, "threshold": threshold}, indent=2), encoding="utf-8")
    pd.DataFrame({"actual": y.astype(int), "probability": p}).to_csv(
        base / "metrics" / "test_predictions.csv", index=False)
    history.to_csv(base / "metrics" / "history.csv", index=False)

    names = ["Legitimate", "Fraud"]
    cm = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1])
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    charts = {
        "confusion_matrix": px.imshow(cm, x=names, y=names, text_auto=True,
                                      labels={"x": "Predicted", "y": "Actual"}),
        "roc_curve": px.line(x=fpr, y=tpr, labels={"x": "False positive rate",
                                                   "y": "True positive rate"}),
        "pr_curve": go.Figure(go.Scatter(x=recall, y=precision)).update_layout(
            xaxis_title="Recall", yaxis_title="Precision"),
        "loss_curves": px.line(history, x="epoch", y=["train_loss", "val_loss"]),
        "training_metrics": px.line(history, x="epoch", y=["train_pr_auc", "val_pr_auc"]),
    }
    for name, fig in charts.items():
        fig.update_layout(title=name.replace("_", " ").title(), template="plotly_dark")
        fig.write_html(base / "plots" / f"{name}.html", include_plotlyjs="cdn")
    return result


def main() -> None:
    from src.model import calibrate, load_checkpoint, predict_logits

    config = load_config()
    model, ckpt = load_checkpoint(resolve(config["paths"]["model"]))
    data = np.load(resolve(config["data"]["processed_dir"]) / "splits.npz")
    p = calibrate(predict_logits(model, data["X_test"]), ckpt["a"], ckpt["b"])
    print(json.dumps(metrics(data["y_test"], p, ckpt["threshold"]), indent=2))


if __name__ == "__main__":
    main()
