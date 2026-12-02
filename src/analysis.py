"""Step 2: find churn patterns across customer segments and save charts."""
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

from src import config

CHURN_COLOR = "#C0392B"
BASE_COLOR = "#1F4E79"


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate (%) and customer count for each value of a column."""
    table = (
        df.groupby(column, observed=True)[config.TARGET]
        .agg(customers="count", churn_rate="mean")
        .assign(churn_rate=lambda t: (t["churn_rate"] * 100).round(1))
        .sort_values("churn_rate", ascending=False)
    )
    return table


def plot_churn_rate(table: pd.DataFrame, title: str, filename: str, overall: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(table.index.astype(str), table["churn_rate"], color=BASE_COLOR)
    ax.axvline(overall, color=CHURN_COLOR, linestyle="--", linewidth=1.2,
               label=f"Average {overall:.1f}%")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Churn rate, %")
    ax.set_title(title, fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def plot_tenure_curve(df: pd.DataFrame) -> None:
    """How churn falls as customers stay longer."""
    curve = df.groupby("tenure")[config.TARGET].mean().rolling(3, min_periods=1).mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve.index, curve.values, color=BASE_COLOR, linewidth=2)
    ax.set_xlabel("Months with the company (tenure)")
    ax.set_ylabel("Churn rate, %")
    ax.set_title("Churn drops sharply after the first year", fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "churn_by_tenure_curve.png", dpi=150)
    plt.close(fig)


def high_risk_segment(df: pd.DataFrame) -> dict:
    """Month-to-month customers in their first year who pay by electronic check."""
    mask = (
        (df["Contract"] == "Month-to-month")
        & (df["tenure"] <= 12)
        & (df["PaymentMethod"] == "Electronic check")
    )
    return {
        "customers": int(mask.sum()),
        "share_of_base_pct": round(float(mask.mean()) * 100, 1),
        "churn_rate_pct": round(float(df.loc[mask, config.TARGET].mean()) * 100, 1),
    }


def run(df: pd.DataFrame | None = None) -> dict:
    config.ensure_dirs()
    if df is None:
        df = pd.read_csv(config.CLEAN_FILE)

    overall = df[config.TARGET].mean() * 100
    print(f"Overall churn rate: {overall:.1f}% of {len(df)} customers")

    segments = {
        "Contract": ("Churn by contract type", "churn_by_contract.png"),
        "PaymentMethod": ("Churn by payment method", "churn_by_payment.png"),
        "InternetService": ("Churn by internet service", "churn_by_internet.png"),
        "tenure_group": ("Churn by customer tenure", "churn_by_tenure_group.png"),
        "num_addons": ("Churn by number of add-on services", "churn_by_addons.png"),
    }

    results = {"overall_churn_pct": round(float(overall), 1), "segments": {}}
    for column, (title, filename) in segments.items():
        table = churn_rate_by(df, column)
        if column == "tenure_group":
            table = table.sort_index()
        print(f"\n{title}:\n{table.to_string()}")
        plot_churn_rate(table, title, filename, overall)
        results["segments"][column] = table["churn_rate"].to_dict()

    plot_tenure_curve(df)

    # Do churners pay more per month?
    charges = df.groupby(config.TARGET)["MonthlyCharges"].median()
    results["median_monthly_charge"] = {"stayed": float(charges[0]), "churned": float(charges[1])}
    print(f"\nMedian monthly charge: stayed ${charges[0]:.2f}, churned ${charges[1]:.2f}")

    results["high_risk_segment"] = high_risk_segment(df)
    print(f"High-risk segment: {results['high_risk_segment']}")
    return results


if __name__ == "__main__":
    run()
