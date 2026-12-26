"""Train, calibrate, evaluate and track. Run: python -m src.train"""
import argparse
import copy
import json

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.config import load_config, resolve
from src.evaluate import best_threshold, metrics, save_report
from src.model import FraudNet, calibrate, load_checkpoint, predict_logits
from src.tracking import register_model, setup_mlflow


def fit(data, params: dict, seed: int = 42):
    """Train with early stopping on validation PR-AUC. Returns best model and history."""
    torch.manual_seed(seed)
    X = torch.from_numpy(data["X_train"])
    y = torch.from_numpy(data["y_train"])
    X_val = torch.from_numpy(data["X_val"])
    y_val = torch.from_numpy(data["y_val"])
    fraud = float(y.sum())
    normal = len(y) - fraud

    model = FraudNet(X.shape[1], params["hidden_sizes"], params["dropout"])
    if params["imbalance"] == "sampler":
        weights = torch.where(y == 1, 1 / fraud, 1 / normal)
        loader = DataLoader(TensorDataset(X, y), batch_size=params["batch_size"],
                            sampler=WeightedRandomSampler(weights, len(y)))
        criterion = nn.BCEWithLogitsLoss()
    else:
        loader = DataLoader(TensorDataset(X, y), batch_size=params["batch_size"], shuffle=True)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(normal / fraud))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])

    history, best_score, best_state, waited = [], -1.0, None, 0
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)

        val_logits = predict_logits(model, data["X_val"])
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        row = {
            "epoch": epoch,
            "train_loss": total / len(y),
            "val_loss": val_loss,
            "train_pr_auc": average_precision_score(
                data["y_train"], predict_logits(model, data["X_train"])),
            "val_pr_auc": average_precision_score(data["y_val"], val_logits),
        }
        history.append(row)
        print(f"epoch {epoch:2d}  train_loss {row['train_loss']:.4f}  "
              f"val_loss {val_loss:.4f}  val_pr_auc {row['val_pr_auc']:.4f}")

        if row["val_pr_auc"] > best_score:
            best_score, waited = row["val_pr_auc"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= params["patience"]:
                print("Early stopping")
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), float(best_score)


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--params", help="JSON file of parameters, e.g. from src.tune")
    args = parser.parse_args()

    params = {**config["training"], "hidden_sizes": config["model"]["hidden_sizes"],
              "dropout": config["model"]["dropout"]}
    if args.params:
        with open(args.params, encoding="utf-8") as f:
            params.update(json.load(f))
    params.update({k: v for k, v in vars(args).items() if v is not None and k != "params"})

    splits = resolve(config["data"]["processed_dir"]) / "splits.npz"
    if not splits.exists():
        raise SystemExit("Run first: python -m src.preprocessing")
    data = np.load(splits)
    data = {name: data[name] for name in data.files}
    setup_mlflow()

    with mlflow.start_run() as run:
        mlflow.log_params({**params, "optimizer": "Adam", "loss": "BCEWithLogitsLoss"})
        model, history, score = fit(data, params, config["split"]["seed"])
        for row in history.to_dict("records"):
            step = int(row.pop("epoch"))
            mlflow.log_metrics(row, step=step)

        # Calibration and threshold both use validation data only
        val_logits = predict_logits(model, data["X_val"])
        platt = LogisticRegression(C=1e6).fit(val_logits.reshape(-1, 1), data["y_val"])
        a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        val_p = calibrate(val_logits, a, b)
        threshold = best_threshold(data["y_val"], val_p)

        test_p = calibrate(predict_logits(model, data["X_test"]), a, b)
        test = metrics(data["y_test"], test_p, threshold)
        mlflow.log_metric("best_val_pr_auc", score)
        mlflow.log_metric("threshold", threshold)
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics(data["y_val"], val_p, threshold).items()
                            if k != "pr_auc"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})

        checkpoint = {
            "state_dict": model.state_dict(),
            "architecture": {"input_size": data["X_train"].shape[1],
                             "hidden_sizes": list(params["hidden_sizes"]),
                             "dropout": float(params["dropout"])},
            "a": a, "b": b, "threshold": threshold,
            "val_pr_auc": score, "run_id": run.info.run_id,
        }
        run_file = resolve("models") / "last_run.pth"
        run_file.parent.mkdir(exist_ok=True)
        torch.save(checkpoint, run_file)
        mlflow.log_artifact(str(run_file), "model")
        mlflow.log_artifact(str(resolve(config["paths"]["scaler"])), "model")

        # Promote only if it beats the saved model on validation (never on test)
        best_path = resolve(config["paths"]["model"])
        if not best_path.exists() or score >= load_checkpoint(best_path)[1]["val_pr_auc"]:
            torch.save(checkpoint, best_path)
            save_report(data["y_test"], test_p, threshold, history)
            mlflow.log_artifacts(str(resolve(config["paths"]["artifacts"]) / "plots"), "plots")
            register_model(run)
            print("Saved as best model.")
        else:
            print("Kept the previous best model (higher validation PR-AUC).")

    print(f"\nThreshold: {threshold:.4f}")
    for name, value in test.items():
        print(f"test {name}: {value:.4f}")


if __name__ == "__main__":
    main()
