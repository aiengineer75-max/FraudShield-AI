import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from components.cards import cards
from components.charts import show
from components.data import predictor, scored_test
from src.config import load_config, resolve
from src.evaluate import metrics


def render():
    st.title("Model Performance")
    test, t = scored_test(), predictor().threshold
    y, p = test["Class"], test["fraud_probability"].to_numpy()
    m = metrics(y, p, t)
    cards([(k.upper().replace("_", "-"), f"{v:.4f}", "#22D3EE") for k, v in m.items()])
    st.caption("Unseen test set. Accuracy is misleading here because fraud is very rare.")

    scores = pd.DataFrame({"metric": list(m), "score": list(m.values())})
    show(px.bar(scores, x="metric", y="score", text_auto=".3f", range_y=[0, 1.1]), "Test metric comparison")
    names = ["Legitimate", "Fraud"]
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    left, right = st.columns(2)
    with left:
        show(px.imshow(confusion_matrix(y, p >= t, labels=[0, 1]), x=names, y=names,
                       text_auto=True, color_continuous_scale=["#111827", "#B91C35", "#F04452"], labels={"x": "Predicted", "y": "Actual"}), "Confusion matrix")
        show(px.line(x=fpr, y=tpr, labels={"x": "False positive rate", "y": "True positive rate"}),
             "ROC curve")
    with right:
        show(px.line(x=recall, y=precision, labels={"x": "Recall", "y": "Precision"}),
             "Precision-recall curve")
        path = resolve(load_config()["paths"]["artifacts"]) / "metrics" / "history.csv"
        history = pd.read_csv(path)
        show(px.line(history, x="epoch", y=["train_loss", "val_loss"]), "Training and validation loss")
    show(px.line(history, x="epoch", y=["train_pr_auc", "val_pr_auc"]), "Training and validation PR-AUC")
