"""Load config.yaml and resolve paths from the project root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if abs(sum(config["split"][k] for k in ("train", "val", "test")) - 1.0) > 1e-6:
        raise ValueError("train, val and test in config.yaml must add up to 1.0")
    return config


def resolve(relative: str) -> Path:
    return ROOT / relative
