# Customer Churn Prediction API

Predicts whether a telecom customer is likely to leave, and serves the model as a REST API.

**Stack:** Python, scikit-learn, FastAPI, Pydantic, MLflow, pytest, Docker, GitHub Actions

## Results (held-out test set, 1,409 customers)

| Metric | Value |
|---|---|
| ROC-AUC | 0.844 |
| PR-AUC | 0.661 |
| Recall (threshold 0.29) | 0.789 |
| Precision (threshold 0.29) | 0.531 |

Data: IBM Telco Customer Churn sample, 7,043 rows, 26.5% churn.
Four candidates were compared with 5-fold cross-validation (baseline ROC-AUC 0.50,
logistic regression 0.846, random forest 0.845, gradient boosting 0.848).
The three real models are very close, so logistic regression would also be a fair choice
when explainability matters more.

The decision threshold was chosen from out-of-fold training predictions (best F1).
Lowering it from 0.50 to 0.29 raises recall from 0.53 to 0.79 at the cost of precision.

## Run

```bash
pip install -r requirements.txt
python -m churn.train            # downloads the data, trains, saves models/churn.joblib
uvicorn churn.api:app --reload   # open http://127.0.0.1:8000/docs
pytest -q
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare experiments
```

Docker: `docker build -t churn-api . && docker run -p 8000:8000 churn-api`

## Limitations
- A public sample dataset, not data from a live business.
- No drift monitoring or retraining schedule.
- The threshold maximises F1; a real project would use the cost of losing a customer.
