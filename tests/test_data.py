"""Unit tests for the cleaning and analysis logic (no download needed)."""
import pandas as pd

from src.analysis import churn_rate_by
from src.data import clean, quality_report


def make_raw() -> pd.DataFrame:
    base = {
        "customerID": ["A", "B", "C"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [0, 5, 60],
        "PhoneService": ["Yes", "No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "PaperlessBilling": ["Yes", "Yes", "No"],
        "Contract": ["Month-to-month", "Month-to-month", "Two year"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)"],
        "MonthlyCharges": [20.0, 80.0, 25.0],
        "TotalCharges": [" ", "400.5", "1500"],
        "Churn": ["No", "Yes", "No"],
    }
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]:
        base[col] = ["Yes", "No", "No internet service"]
    return pd.DataFrame(base)


def test_blank_total_charges_become_zero_for_new_customers():
    df = clean(make_raw())
    assert df["TotalCharges"].dtype == float
    assert df.loc[0, "TotalCharges"] == 0


def test_yes_no_columns_are_binary():
    df = clean(make_raw())
    assert set(df["Churn"]) <= {0, 1}
    assert df["Churn"].tolist() == [0, 1, 0]


def test_no_service_values_are_merged_into_no():
    df = clean(make_raw())
    assert "No phone service" not in df["MultipleLines"].values
    assert "No internet service" not in df["OnlineSecurity"].values


def test_addon_count():
    df = clean(make_raw())
    assert df["num_addons"].tolist() == [6, 0, 0]


def test_quality_report_detects_blanks():
    report = quality_report(make_raw())
    assert report["rows"] == 3
    assert report["blank_total_charges"] == 1
    assert report["duplicate_ids"] == 0


def test_churn_rate_by_contract():
    table = churn_rate_by(clean(make_raw()), "Contract")
    assert table.loc["Month-to-month", "churn_rate"] == 50.0
    assert table.loc["Two year", "churn_rate"] == 0.0
