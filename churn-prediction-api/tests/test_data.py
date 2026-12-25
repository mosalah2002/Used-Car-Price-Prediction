import pandas as pd

from churn.data import clean


def test_blank_total_for_new_customer_becomes_zero():
    raw = pd.DataFrame({"tenure": [0, 5], "TotalCharges": [" ", "250.5"]})
    result = clean(raw)
    assert result["TotalCharges"].tolist() == [0.0, 250.5]
    assert raw["TotalCharges"].tolist() == [" ", "250.5"]  # input is not modified
