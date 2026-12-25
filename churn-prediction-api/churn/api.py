"""Serve the trained churn model.

Run:  uvicorn churn.api:app --reload     (then open http://127.0.0.1:8000/docs)
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "churn.joblib"

YesNo = Literal["Yes", "No"]
InternetAddOn = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer. Unknown fields and unknown categories are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
                "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
                "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
                "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5,
                "TotalCharges": 190.0,
            }
        },
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddOn
    OnlineBackup: InternetAddOn
    DeviceProtection: InternetAddOn
    TechSupport: InternetAddOn
    StreamingTV: InternetAddOn
    StreamingMovies: InternetAddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at start-up. Only load model files you created yourself.
    app.state.bundle = joblib.load(os.getenv("MODEL_PATH", DEFAULT_MODEL))
    yield


app = FastAPI(title="Customer Churn API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": app.state.bundle["name"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    bundle = app.state.bundle
    frame = pd.DataFrame([customer.model_dump()])
    probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    return Prediction(
        churn_probability=round(probability, 4),
        will_churn=probability >= bundle["threshold"],
        threshold=bundle["threshold"],
    )
