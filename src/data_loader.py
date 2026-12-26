"""Load and validate the credit card transaction CSV."""
import numpy as np
import pandas as pd

from src.config import load_config, resolve

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Return a clean numeric copy, or raise ValueError explaining the problem."""
    required = FEATURES + (["Class"] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The file has no rows.")

    columns = FEATURES + (["Class"] if "Class" in df.columns else [])
    clean = df[columns].apply(pd.to_numeric, errors="coerce")

    bad = ~np.isfinite(clean[FEATURES]).all(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows have missing or non-numeric feature values.")
    if (clean["Amount"] < 0).any():
        raise ValueError("Amount cannot be negative.")
    if "Class" in clean.columns:
        if not clean["Class"].isin([0, 1]).all():
            raise ValueError("Class must contain only 0 or 1.")
        clean["Class"] = clean["Class"].astype(int)
    return clean


def load_dataset() -> pd.DataFrame:
    path = resolve(load_config()["data"]["raw_path"])
    if not path.exists():
        path = path.with_name(path.name + ".gz")   # compressed copy used for deployment
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found. Put creditcard.csv here: {path}")
    return validate(pd.read_csv(path))
