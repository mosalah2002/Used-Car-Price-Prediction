"""API tests. They train a tiny model on random rows, so no download is needed."""

import typing

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from churn.api import Customer, app
from churn.data import FEATURES
from churn.train import build_pipeline

EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


def random_rows(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    columns = {}
    for name, field in Customer.model_fields.items():
        choices = typing.get_args(field.annotation)
        if choices:
            columns[name] = rng.choice(np.array(choices, dtype=object), n)
        else:
            columns[name] = rng.integers(0, 100, n)
    frame = pd.DataFrame(columns)
    return frame.astype({"SeniorCitizen": int})[FEATURES]


@pytest.fixture
def client(tmp_path, monkeypatch):
    X = random_rows(80)
    pipeline = build_pipeline(LogisticRegression()).fit(X, np.arange(80) % 2)
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipeline, "threshold": 0.3, "name": "test"}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model": "test"}


def test_predict_returns_a_probability(client):
    body = client.post("/predict", json=EXAMPLE).json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["will_churn"] == (body["churn_probability"] >= body["threshold"])


@pytest.mark.parametrize(
    "change",
    [{"Contract": "Weekly"}, {"tenure": -1}, {"unknown_field": 1}],
)
def test_predict_rejects_bad_input(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_api_schema_matches_training_features():
    assert set(Customer.model_fields) == set(FEATURES)
