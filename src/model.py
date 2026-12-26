"""The fraud network and helpers to run a saved copy of it."""
import numpy as np
import torch
from torch import nn


class FraudNet(nn.Module):
    def __init__(self, input_size=30, hidden_sizes=(64, 32), dropout=0.3):
        super().__init__()
        h1, h2 = hidden_sizes
        self.layers = nn.Sequential(
            nn.Linear(input_size, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)   # raw logits


def predict_logits(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


def calibrate(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits.astype("float64") + b, -50, 50)
    return 1 / (1 + np.exp(-z))


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = FraudNet(**ckpt["architecture"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
