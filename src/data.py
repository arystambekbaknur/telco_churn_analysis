"""Step 1: download, validate and clean the Telco customer data."""
import urllib.request

import pandas as pd

from src import config

YES_NO_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]


def download_data(force: bool = False) -> None:
    """Download the raw CSV once and reuse the local copy afterwards."""
    config.ensure_dirs()
    if config.RAW_FILE.exists() and not force:
        print(f"Raw data already present: {config.RAW_FILE.name}")
        return
    print("Downloading dataset...")
    urllib.request.urlretrieve(config.DATA_URL, config.RAW_FILE)
    print(f"Saved to {config.RAW_FILE}")


def load_raw() -> pd.DataFrame:
    return pd.read_csv(config.RAW_FILE)


def quality_report(df: pd.DataFrame) -> dict:
    """Basic data-quality numbers, printed and returned for testing."""
    report = {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_ids": int(df["customerID"].duplicated().sum()),
        # TotalCharges is stored as text; blanks hide as " " instead of NaN
        "blank_total_charges": int((df["TotalCharges"].astype(str).str.strip() == "").sum()),
    }
    for key, value in report.items():
        print(f"  {key}: {value}")
    return report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and simplify categories so the data is ready for analysis."""
    df = df.copy()

    # TotalCharges: text -> number. Blank values belong to brand-new customers
    # (tenure = 0) who have not been billed yet, so 0 is the correct value.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[df["tenure"] == 0, "TotalCharges"].fillna(0)

    # Yes/No columns -> 1/0
    for col in YES_NO_COLUMNS:
        df[col] = (df[col] == "Yes").astype(int)

    # "No internet service" / "No phone service" mean the same as "No"
    df = df.replace({"No internet service": "No", "No phone service": "No"})

    # Readable tenure groups for reporting
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
    )

    # Number of add-on services a customer uses (a simple engagement signal)
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
    df["num_addons"] = (df[addons] == "Yes").sum(axis=1)

    return df


def run() -> pd.DataFrame:
    download_data()
    raw = load_raw()
    print("Data quality (raw):")
    quality_report(raw)
    df = clean(raw)
    df.to_csv(config.CLEAN_FILE, index=False)
    print(f"Clean data saved: {config.CLEAN_FILE.name} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    run()
