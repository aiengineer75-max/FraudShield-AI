"""Deduplicate, split and scale. Run: python -m src.preprocessing"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve
from src.data_loader import FEATURES, load_dataset
from src.feature_engineering import engineer


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    # Identical features with different labels are ambiguous, so drop them all
    return df[~df.duplicated(subset=FEATURES, keep=False)].reset_index(drop=True)


def split(df: pd.DataFrame, cfg: dict):
    seed = cfg["seed"]
    holdout = cfg["val"] + cfg["test"]
    train, rest = train_test_split(df, test_size=holdout, stratify=df["Class"], random_state=seed)
    val, test = train_test_split(rest, test_size=cfg["test"] / holdout,
                                 stratify=rest["Class"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def transform(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(engineer(df)).astype("float32")


def main() -> None:
    config = load_config()
    raw = load_dataset()
    df = remove_duplicates(raw) if config["data"]["drop_duplicates"] else raw
    parts = split(df, config["split"])

    scaler = StandardScaler().fit(engineer(parts["train"]))   # training data only

    out = resolve(config["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    scaler_path = resolve(config["paths"]["scaler"])
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    arrays, summary = {}, {"raw_rows": len(raw), "rows_used": len(df),
                           "rows_removed": len(raw) - len(df)}
    for name, part in parts.items():
        arrays[f"X_{name}"] = transform(part, scaler)
        arrays[f"y_{name}"] = part["Class"].to_numpy(dtype="float32")
        summary[name] = {"rows": len(part), "fraud": int(part["Class"].sum())}
    np.savez_compressed(out / "splits.npz", **arrays)
    parts["test"].to_csv(out / "test_raw.csv", index=False)   # unseen rows for demos
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
