"""Score transactions. Run: python -m src.predict input.csv --output scored.csv"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.data_loader import validate
from src.model import calibrate, load_checkpoint, predict_logits
from src.preprocessing import transform


def risk_levels(p: np.ndarray, threshold: float, medium_ratio: float) -> np.ndarray:
    return np.select([p >= threshold, p >= threshold * medium_ratio],
                     ["High", "Medium"], default="Low")


class FraudPredictor:
    def __init__(self):
        config = load_config()
        model_path = resolve(config["paths"]["model"])
        scaler_path = resolve(config["paths"]["scaler"])
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("No trained model. Run: python -m src.train")
        self.model, self.checkpoint = load_checkpoint(model_path)
        self.scaler = joblib.load(scaler_path)   # only ever load your own scaler file
        self.threshold = self.checkpoint["threshold"]
        self.medium_ratio = config["risk"]["medium_ratio"]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        clean = validate(df, require_target=False)
        X = transform(clean, self.scaler)
        p = calibrate(predict_logits(self.model, X),
                      self.checkpoint["a"], self.checkpoint["b"])
        result = clean.copy()
        result["fraud_probability"] = p
        result["normal_probability"] = 1 - p
        result["prediction"] = np.where(p >= self.threshold,
                                        "Flagged as likely fraud", "Likely legitimate")
        result["risk_level"] = risk_levels(p, self.threshold, self.medium_ratio)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output", default="artifacts/reports/predictions.csv")
    args = parser.parse_args()
    try:
        result = FraudPredictor().predict(pd.read_csv(args.input))
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    result.to_csv(args.output, index=False)
    print(result["risk_level"].value_counts().to_string())
    if "Class" in result.columns:
        print(pd.crosstab(result["Class"], result["risk_level"]).to_string())
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
