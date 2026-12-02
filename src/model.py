"""Step 3: train churn prediction models and explain what drives churn."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, recall_score,
                             roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "num_addons"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor()),
            # class_weight="balanced" because only ~1 in 4 customers churns
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", GradientBoostingClassifier(random_state=config.RANDOM_STATE)),
        ]),
    }


def split(df: pd.DataFrame):
    X = df[NUMERIC + CATEGORICAL].copy()
    X["SeniorCitizen"] = X["SeniorCitizen"].astype(str)
    y = df[config.TARGET]
    # stratify keeps the same churn share in train and test sets
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            stratify=y, random_state=config.RANDOM_STATE)


def plot_roc(models: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("ROC curve on test set", fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def plot_importance(model, X_test, y_test, top_n: int = 10) -> pd.Series:
    """Permutation importance: how much AUC drops when a feature is shuffled."""
    result = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                    n_repeats=10, random_state=config.RANDOM_STATE)
    importance = (pd.Series(result.importances_mean, index=X_test.columns)
                  .sort_values(ascending=False).head(top_n))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(importance.index[::-1], importance.values[::-1], color="#1F4E79")
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
    ax.set_title("Top drivers of churn (Gradient Boosting)", fontsize=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    return importance


def run(df: pd.DataFrame | None = None) -> dict:
    config.ensure_dirs()
    if df is None:
        df = pd.read_csv(config.CLEAN_FILE)

    X_train, X_test, y_train, y_test = split(df)
    models = build_models()
    metrics = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        metrics[name] = {
            "roc_auc": round(roc_auc_score(y_test, proba), 3),
            "recall_churn": round(recall_score(y_test, pred), 3),
        }
        print(f"\n=== {name} ===")
        print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))
        print(f"ROC-AUC: {metrics[name]['roc_auc']}")

    plot_roc(models, X_test, y_test)
    importance = plot_importance(models["Gradient Boosting"], X_test, y_test)
    print("\nTop churn drivers:\n" + importance.round(4).to_string())

    output = {"metrics": metrics, "top_drivers": importance.round(4).to_dict()}
    with open(config.REPORTS_DIR / "model_metrics.json", "w") as f:
        json.dump(output, f, indent=2)
    return output


if __name__ == "__main__":
    run()
