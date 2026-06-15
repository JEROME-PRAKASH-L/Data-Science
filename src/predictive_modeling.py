"""
predictive_modeling.py
----------------------
Step 4 of the project: train supervised machine-learning models on the cleaned
e-commerce dataset.

The script evaluates two practical prediction tasks:
  1. Regression: predict order revenue.
  2. Classification: predict whether an order is high-value.

Run:  python src/predictive_modeling.py   (runs cleaning first if needed)
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLEAN_PATH = os.path.join(ROOT, "data/processed/sales_data_clean.csv")
REPORT_DIR = os.path.join(ROOT, "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")

RANDOM_STATE = 42
FEATURES = [
    "category",
    "region",
    "payment_method",
    "quantity",
    "unit_price",
    "customer_age",
    "order_month",
]
NUMERIC_FEATURES = ["quantity", "unit_price", "customer_age"]
CATEGORICAL_FEATURES = ["category", "region", "payment_method", "order_month"]

sns.set_theme(style="whitegrid", palette="deep")


def load_clean() -> pd.DataFrame:
    if not os.path.exists(CLEAN_PATH):
        from clean_data import clean

        clean()

    df = pd.read_csv(CLEAN_PATH, parse_dates=["order_date"])
    if "order_month" not in df.columns:
        df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def save_figure(fig, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def evaluate_regression(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES]
    y = df["revenue"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8, random_state=RANDOM_STATE
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        rows.append(
            {
                "model": name,
                "mae": mean_absolute_error(y_test, pred),
                "rmse": np.sqrt(mean_squared_error(y_test, pred)),
                "r2": r2_score(y_test, pred),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("rmse")
    os.makedirs(REPORT_DIR, exist_ok=True)
    metrics.to_csv(os.path.join(REPORT_DIR, "model_metrics_regression.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=metrics, x="rmse", y="model", hue="model", legend=False, ax=ax)
    ax.set(
        title="Regression Model Comparison",
        xlabel="RMSE (lower is better)",
        ylabel="",
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3)
    save_figure(fig, "06_regression_model_comparison.png")

    return metrics


def evaluate_classification(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    threshold = float(df["revenue"].quantile(0.75))
    y = (df["revenue"] >= threshold).astype(int)
    x = df[FEATURES]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=6, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    rows = []
    roc_curves = {}
    best_pipe = None
    best_auc = -1.0
    best_name = ""

    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        proba = pipe.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "roc_auc": auc,
            }
        )
        roc_curves[name] = roc_curve(y_test, proba)
        if auc > best_auc:
            best_auc = auc
            best_pipe = pipe
            best_name = name

    metrics = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    metrics.to_csv(
        os.path.join(REPORT_DIR, "model_metrics_classification.csv"), index=False
    )

    best_pred = best_pipe.predict(x_test)
    report = classification_report(
        y_test,
        best_pred,
        target_names=["standard_order", "high_value_order"],
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(REPORT_DIR, "classification_report_best_model.csv")
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Standard", "High value"],
        yticklabels=["Standard", "High value"],
        ax=ax,
    )
    ax.set(
        title=f"Confusion Matrix - {best_name}",
        xlabel="Predicted label",
        ylabel="True label",
    )
    save_figure(fig, "07_classification_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (fpr, tpr, _) in roc_curves.items():
        auc = metrics.loc[metrics["model"] == name, "roc_auc"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set(
        title="ROC Curve for High-Value Order Prediction",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.legend(loc="lower right")
    save_figure(fig, "08_classification_roc_curve.png")

    return metrics, threshold


def write_modeling_report(
    regression_metrics: pd.DataFrame,
    classification_metrics: pd.DataFrame,
    high_value_threshold: float,
) -> None:
    best_regression = regression_metrics.iloc[0]
    best_classification = classification_metrics.iloc[0]
    path = os.path.join(REPORT_DIR, "modeling_findings.md")
    content = f"""# Predictive Modeling Findings

## Objective

Train and evaluate supervised machine-learning models on the cleaned
e-commerce orders dataset.

## Prediction Tasks

- **Regression:** predict each order's `revenue`.
- **Classification:** predict whether an order is high-value. In this project,
  high-value means revenue is at or above the 75th percentile
  ({high_value_threshold:,.2f}).

## Best Results

| Task | Best model | Main metric | Score |
|------|------------|-------------|-------|
| Regression | {best_regression['model']} | RMSE | {best_regression['rmse']:,.2f} |
| Classification | {best_classification['model']} | ROC-AUC | {best_classification['roc_auc']:.3f} |

## What the Evaluation Shows

- Tree-based models handle the interaction between `quantity`, `unit_price`,
  category, region, and order month better than a plain linear baseline.
- The confusion matrix shows how often the best classifier separates standard
  orders from high-value orders.
- The ROC curve compares classifiers across thresholds, which is useful when
  the business wants to tune the balance between false positives and false
  negatives.

## Generated Outputs

- `reports/model_metrics_regression.csv`
- `reports/model_metrics_classification.csv`
- `reports/classification_report_best_model.csv`
- `reports/figures/06_regression_model_comparison.png`
- `reports/figures/07_classification_confusion_matrix.png`
- `reports/figures/08_classification_roc_curve.png`
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"wrote {path}")


def main() -> None:
    df = load_clean()
    regression_metrics = evaluate_regression(df)
    classification_metrics, threshold = evaluate_classification(df)
    write_modeling_report(regression_metrics, classification_metrics, threshold)

    print("\n=== REGRESSION METRICS ===")
    print(regression_metrics.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\n=== CLASSIFICATION METRICS ===")
    print(classification_metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nHigh-value threshold: revenue >= {threshold:,.2f}")


if __name__ == "__main__":
    main()
