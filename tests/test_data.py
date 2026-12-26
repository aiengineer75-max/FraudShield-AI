import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data_loader import FEATURES, validate
from src.feature_engineering import engineer
from src.preprocessing import remove_duplicates, split


def table(rows=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((rows, 30)), columns=FEATURES)
    df["Class"] = (np.arange(rows) % 10 == 0).astype(int)
    return df


def test_valid_table_is_accepted():
    assert validate(table()).shape == (200, 31)


@pytest.mark.parametrize("broken", [
    lambda d: d.drop(columns="V3"),
    lambda d: d.assign(Amount=-1),
    lambda d: d.assign(Class=2),
    lambda d: d.assign(V1="abc"),
    lambda d: d.assign(V2=np.inf),
    lambda d: d.iloc[0:0],
])
def test_invalid_tables_are_rejected(broken):
    with pytest.raises(ValueError):
        validate(broken(table()))


def test_duplicates_are_removed():
    df = table()
    assert len(remove_duplicates(pd.concat([df, df.head(5)]))) == len(df)


def test_split_is_disjoint_and_stratified():
    parts = split(table(), load_config()["split"])
    indexes = [set(p.index) for p in parts.values()]
    assert sum(len(i) for i in indexes) == len(set.union(*indexes)) == 200
    assert all(p["Class"].sum() > 0 for p in parts.values())


def test_engineering_keeps_30_features_and_input_unchanged():
    df = table()
    before = df.copy()
    assert list(engineer(df).columns) == FEATURES
    pd.testing.assert_frame_equal(df, before)
