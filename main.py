"""Project health check: python main.py"""
import importlib
import sys

PACKAGES = ["numpy", "pandas", "torch", "sklearn", "optuna", "mlflow",
            "plotly", "matplotlib", "seaborn", "streamlit", "yaml", "joblib"]


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    failed = []
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"  OK      {name} {getattr(module, '__version__', '')}")
        except Exception as error:
            failed.append(name)
            print(f"  FAILED  {name}: {error}")
    if failed:
        print("Run: pip install -r requirements.txt")
        return 1

    from src.data_loader import load_dataset
    try:
        df = load_dataset()
    except (FileNotFoundError, ValueError) as error:
        print(f"Dataset problem: {error}")
        return 1

    fraud = int(df["Class"].sum())
    print(f"\nRows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Fraud: {fraud:,} ({fraud / len(df):.3%})")
    print(f"Duplicate rows: {int(df.duplicated().sum()):,}")
    print("Setup complete. All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
