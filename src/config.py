"""Project paths and settings in one place."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_FILE = RAW_DIR / "Telco-Customer-Churn.csv"
CLEAN_FILE = PROCESSED_DIR / "telco_clean.csv"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_dirs() -> None:
    """Create all output folders if they do not exist yet."""
    for folder in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
