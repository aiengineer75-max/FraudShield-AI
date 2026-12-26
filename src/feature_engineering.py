"""Row-wise feature transforms, shared by training and prediction."""
import numpy as np
import pandas as pd

from src.data_loader import FEATURES


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the 30 features in a fixed order and compress the skewed Amount."""
    X = df[FEATURES].astype("float64").copy()
    X["Amount"] = np.log1p(X["Amount"])
    return X
