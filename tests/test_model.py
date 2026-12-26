import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.config import load_config, resolve
from src.data_loader import FEATURES
from src.model import FraudNet, calibrate
from src.predict import FraudPredictor, risk_levels


def test_output_shape_and_parameter_count():
    model = FraudNet(30, [128, 64], 0.3)
    assert model(torch.zeros(5, 30)).shape == (5,)
    assert sum(p.numel() for p in model.parameters()) == 12289


def test_calibrated_values_are_probabilities():
    p = calibrate(np.array([-1000.0, 0.0, 1000.0]), 1.0, 0.0)
    assert ((p >= 0) & (p <= 1)).all() and p[1] == 0.5


def test_risk_levels():
    p = np.array([0.1, 0.2, 0.39, 0.4, 0.9])
    assert list(risk_levels(p, 0.4, 0.5)) == ["Low", "Medium", "Medium", "High", "High"]


def test_trained_model_predicts():
    paths = load_config()["paths"]
    if not resolve(paths["model"]).exists():
        pytest.skip("no trained model")
    import pandas as pd
    sample = pd.DataFrame(np.zeros((3, 30)), columns=FEATURES)
    result = FraudPredictor().predict(sample)
    assert len(result) == 3
    assert result["fraud_probability"].between(0, 1).all()
    assert np.allclose(result["fraud_probability"] + result["normal_probability"], 1)
