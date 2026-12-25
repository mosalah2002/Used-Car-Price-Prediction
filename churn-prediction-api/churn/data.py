"""Load and clean the IBM Telco Customer Churn sample dataset."""

import urllib.request
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def download(path: Path = DATA_PATH) -> Path:
    """Download the CSV once and reuse the local copy afterwards."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix column types. Returns a copy."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Blank totals belong to brand-new customers who have not been billed yet.
    new_customer = df["tenure"] == 0
    df.loc[new_customer, "TotalCharges"] = df.loc[new_customer, "TotalCharges"].fillna(0)
    return df


def load() -> tuple[pd.DataFrame, pd.Series]:
    """Return features and a 0/1 churn target."""
    df = clean(pd.read_csv(download()))
    return df[FEATURES], (df[TARGET] == "Yes").astype(int)
