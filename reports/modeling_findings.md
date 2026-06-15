# Predictive Modeling Findings

## Objective

Train and evaluate supervised machine-learning models on the cleaned
e-commerce orders dataset.

## Prediction Tasks

- **Regression:** predict each order's `revenue`.
- **Classification:** predict whether an order is high-value. In this project,
  high-value means revenue is at or above the 75th percentile
  (1,105.16).

## Best Results

| Task | Best model | Main metric | Score |
|------|------------|-------------|-------|
| Regression | Random Forest Regressor | RMSE | 14.67 |
| Classification | Decision Tree Classifier | ROC-AUC | 1.000 |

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
