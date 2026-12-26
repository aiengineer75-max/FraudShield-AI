"""Optuna search on validation PR-AUC. Run: python -m src.tune --trials 20"""
import argparse
import json

import mlflow
import numpy as np
import optuna

from src.config import load_config, resolve
from src.tracking import setup_mlflow
from src.train import fit

LAYERS = {"32-16": [32, 16], "64-32": [64, 32], "128-64": [128, 64], "64-64": [64, 64]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    config = load_config()
    splits = resolve(config["data"]["processed_dir"]) / "splits.npz"
    if not splits.exists():
        raise SystemExit("Run first: python -m src.preprocessing")
    with np.load(splits) as file:   # the test arrays are deliberately not loaded
        data = {k: file[k] for k in ("X_train", "y_train", "X_val", "y_val")}
    base = {**config["training"], "hidden_sizes": config["model"]["hidden_sizes"],
            "dropout": config["model"]["dropout"]}

    def objective(trial):
        params = {
            **base,
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
            "hidden_sizes": LAYERS[trial.suggest_categorical("layers", list(LAYERS))],
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        }
        trial.set_user_attr("params", params)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            _, _, score = fit(data, params, config["split"]["seed"])
            mlflow.log_metric("best_val_pr_auc", score)
        return score

    setup_mlflow()
    reports = resolve(config["paths"]["artifacts"]) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config["split"]["seed"]))

    def save(study, trial):   # after every trial, so Ctrl+C loses little
        study.trials_dataframe().to_csv(reports / "optuna_trials.csv", index=False)
        (reports / "best_params.json").write_text(
            json.dumps(study.best_trial.user_attrs["params"], indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="optuna-search"):
        study.optimize(objective, n_trials=args.trials, callbacks=[save])
        mlflow.log_metric("best_val_pr_auc", study.best_value)
        mlflow.log_artifact(str(reports / "best_params.json"))
        mlflow.log_artifact(str(reports / "optuna_trials.csv"))

    print(f"\nBest validation PR-AUC: {study.best_value:.4f}")
    print((reports / "best_params.json").read_text(encoding="utf-8"))
    print("Now run: python -m src.train --params artifacts/reports/best_params.json")


if __name__ == "__main__":
    main()
