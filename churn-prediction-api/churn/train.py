"""Compare models, pick a decision threshold, evaluate once on the test set, save.

Usage:  python -m churn.train [--no-mlflow]
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, NUMERIC, load

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
SEED = 42

CANDIDATES = {
    "baseline": DummyClassifier(strategy="prior"),
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=SEED
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=3, max_iter=200, random_state=SEED
    ),
}


def build_pipeline(estimator) -> Pipeline:
    """Preprocessing lives inside the pipeline, so CV folds never leak."""
    preprocess = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def best_f1_threshold(y_true, probabilities) -> float:
    thresholds = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, probabilities >= t) for t in thresholds]
    return round(float(thresholds[int(np.argmax(scores))]), 2)


def evaluate(y_true, probabilities, threshold: float) -> dict:
    predicted = probabilities >= threshold
    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "precision": precision_score(y_true, predicted),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
    }


def log_to_mlflow(cv_results: dict, best: str, test_metrics: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("telco-churn")
    for name, scores in cv_results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_metrics(scores)
            if name == best:
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-mlflow", action="store_true", help="skip experiment tracking")
    args = parser.parse_args()

    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    cv_results = {}
    for name, estimator in CANDIDATES.items():
        scores = cross_validate(
            build_pipeline(estimator), X_train, y_train, cv=cv,
            scoring=["roc_auc", "average_precision"],
        )
        cv_results[name] = {
            "cv_roc_auc": float(scores["test_roc_auc"].mean()),
            "cv_pr_auc": float(scores["test_average_precision"].mean()),
        }
        print(f"{name:24s} " + "  ".join(f"{k}={v:.3f}" for k, v in cv_results[name].items()))

    best = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc"])
    pipeline = build_pipeline(CANDIDATES[best])

    # The threshold comes from out-of-fold training predictions, never from the test set.
    out_of_fold = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, out_of_fold)

    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, probabilities, threshold)
    default_metrics = evaluate(y_test, probabilities, 0.5)

    print(f"\nbest model: {best} | threshold: {threshold}")
    print("test @ chosen threshold:", {k: round(v, 3) for k, v in test_metrics.items()})
    print("test @ 0.50            :", {k: round(v, 3) for k, v in default_metrics.items()})

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "name": best}, MODEL_PATH)

    METRICS_PATH.parent.mkdir(exist_ok=True)
    report = {
        "rows": len(X),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "churn_rate": float(y.mean()),
        "cross_validation": cv_results,
        "best_model": best,
        "threshold": threshold,
        "test": test_metrics,
        "test_at_0.50": default_metrics,
        "confusion_matrix": confusion_matrix(y_test, probabilities >= threshold).tolist(),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))

    if not args.no_mlflow:
        log_to_mlflow(cv_results, best, test_metrics)


if __name__ == "__main__":
    main()
