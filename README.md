# FraudShield AI
**Intelligent Transaction Security & Risk Intelligence**

A PyTorch neural network that scores credit card transactions for fraud risk, tracked with MLflow,
tuned with Optuna and explored through a Streamlit dashboard. Predictions are risk assessments, not proof of fraud.

## Problem and objectives
Fraud is very rare, so a model can be over 99% accurate while catching nothing. The goals are to find fraud with
good precision and recall, give a probability and risk level, track experiments and present the results clearly.

## Dataset
[Kaggle credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions,
492 frauds (0.173%), no missing values. Features are `Time`, `V1`–`V28` (anonymised PCA components) and `Amount`.
There are 1,081 duplicate rows; after removing them 283,726 rows remain, with 473 frauds.
Split (stratified): train 198,608 (331 frauds), validation 42,559 (71), test 42,559 (71).

## Technology
Python, Pandas, NumPy, PyTorch, scikit-learn, Optuna, MLflow, Plotly, Matplotlib, Seaborn, Streamlit, pytest.

## Architecture
```
CSV -> validate -> remove duplicates -> split -> log(Amount) + scale (fit on train)
    -> PyTorch network (tuned by Optuna, tracked in MLflow)
    -> Platt calibration + F1 threshold (validation data) -> Streamlit dashboard
```

## Folder structure
```
src/     data, preprocessing, EDA, model, training, evaluation, tuning, prediction, tracking
app/     dashboard.py, components/, views/ (seven pages)
tests/   automated tests          notebooks/  exploratory analysis
data/    raw/, processed/         models/     saved model and scaler
artifacts/  plots, reports, metrics
```

## Deep learning model
Initial design: 30 → 64 → 32 → 1 (`config.yaml`). Optuna's selected final model:

**30 → 128 (ReLU) → 64 (ReLU) → Dropout 0.38 → 1**, 12,289 trainable parameters.

Loss `BCEWithLogitsLoss` with `pos_weight`, Adam, learning rate 0.000433, batch size 256,
weight decay 1.2e-6, early stopping (patience 7) on validation PR-AUC.

## MLflow
Experiment `FraudShield-AI` logs parameters, metrics, artifacts and Optuna trials to `mlflow.db`.
The best model is registered as `FraudShield-ANN`.

## Installation (Windows, tested with Python 3.14)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Save the Kaggle file as `data/raw/creditcard.csv`.

## Run
```powershell
python main.py
python -m src.eda
python -m src.preprocessing
python -m src.train
python -m src.tune --trials 20
python -m src.train --params artifacts/reports/best_params.json
python -m src.predict data/processed/test_raw.csv
streamlit run app/dashboard.py
mlflow ui --backend-store-uri sqlite:///mlflow.db   # second terminal
python -m pytest -q
```

## Results (unseen test set, threshold 0.219)
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.9992 | 0.7500 | 0.8028 | 0.7755 | 0.9584 | 0.7700 |

| | Predicted legitimate | Predicted fraud |
|---|---|---|
| Actual legitimate | 42,469 | 19 |
| Actual fraud | 14 | 57 |

Compared with the first 64-32 model, the tuned model caught 57 frauds instead of 51, with 19 false alarms
instead of 16. PR-AUC stayed about the same (0.772 to 0.770).

## Limitations
- Overfitting: final-epoch training loss was 0.016 and validation loss 3.59. The best PR-AUC epoch was saved.
- Only 71 frauds in validation and in test, so scores can change noticeably between runs or splits.
- The split is random, not by time, so real future performance may be lower.
- Anonymised features prevent human-readable explanations.

## Screenshots
![Overview](docs/screenshots/overview.png)
![Fraud detection](docs/screenshots/fraud_detection.png)
![Model performance](docs/screenshots/model_performance.png)
![Neural network](docs/screenshots/neural_network.png)
![MLflow](docs/screenshots/mlflow.png)

## Future improvements
Time-based validation, stronger regularisation, comparison with tree-based models such as XGBoost,
permutation feature importance and monitoring for data drift.
