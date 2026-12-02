"""Run the whole pipeline: data -> analysis -> model -> summary report."""
import json

from src import analysis, config, data, model


def main() -> None:
    print("STEP 1/3  Load and clean data")
    df = data.run()

    print("\nSTEP 2/3  Find churn patterns")
    patterns = analysis.run(df)

    print("\nSTEP 3/3  Train and evaluate models")
    results = model.run(df)

    summary = {"patterns": patterns, "model": results}
    with open(config.REPORTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDone. Charts in {config.FIGURES_DIR}, summary in reports/summary.json")


if __name__ == "__main__":
    main()
