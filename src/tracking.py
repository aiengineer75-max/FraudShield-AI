"""MLflow setup and model registration."""
import mlflow
from mlflow import MlflowClient

from src.config import ROOT, load_config


def setup_mlflow() -> None:
    cfg = load_config()["mlflow"]
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    name = cfg["experiment_name"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(name)


def register_model(run, name="FraudShield-ANN") -> None:
    """Register the run's model folder. A failure here never loses the training."""
    try:
        client = MlflowClient()
        if not client.search_registered_models(f"name = '{name}'"):
            client.create_registered_model(name)
        version = client.create_model_version(
            name, f"{run.info.artifact_uri}/model", run_id=run.info.run_id)
        print(f"Registered {name} version {version.version}")
    except Exception as error:
        print(f"Warning: model was saved but not registered ({error})")
