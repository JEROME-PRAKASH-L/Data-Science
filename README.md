# Data Science Projects: Cleaning, Visualization & Predictive Modeling

> Thiranex Skill Development internship work covering data cleaning, visual
> analysis, and supervised machine-learning model evaluation.

This repository contains a complete, reproducible data science workflow using a
synthetic e-commerce orders dataset:

1. Generate a deliberately messy raw dataset.
2. Clean missing values, duplicates, inconsistent text, and outliers.
3. Visualize business insights.
4. Train and evaluate predictive machine-learning models.

## Key Features

- Uses **Pandas** and **NumPy** for data preparation.
- Uses **Matplotlib** and **Seaborn** for visual reports.
- Uses **scikit-learn** for supervised learning.
- Applies **Linear Regression**, **Decision Trees**, and **Random Forests**.
- Splits data into train/test sets and compares model performance.
- Visualizes model evaluation with a **confusion matrix** and **ROC curves**.

## Project Structure

```
.
├── data/
│   ├── raw/sales_data_raw.csv
│   └── processed/sales_data_clean.csv
├── src/
│   ├── generate_raw_data.py
│   ├── clean_data.py
│   ├── visualize.py
│   └── predictive_modeling.py
├── reports/
│   ├── figures/
│   ├── findings.md
│   ├── modeling_findings.md
│   ├── model_metrics_regression.csv
│   ├── model_metrics_classification.csv
│   └── classification_report_best_model.csv
├── requirements.txt
├── REPORT.md
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt

python src/generate_raw_data.py
python src/clean_data.py
python src/visualize.py
python src/predictive_modeling.py
```

Each script prints the files it creates, so the full pipeline is auditable.

## Predictive Modeling

The modeling script trains two supervised-learning tasks from the cleaned data:

- **Regression:** predict each order's `revenue`.
- **Classification:** predict whether an order is high-value.

The script compares:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Decision Tree Classifier
- Random Forest Classifier

Generated outputs include:

- `reports/model_metrics_regression.csv`
- `reports/model_metrics_classification.csv`
- `reports/classification_report_best_model.csv`
- `reports/figures/06_regression_model_comparison.png`
- `reports/figures/07_classification_confusion_matrix.png`
- `reports/figures/08_classification_roc_curve.png`

## Expected Outcome

This project gives hands-on experience in:

- supervised learning,
- train/test model evaluation,
- regression and classification metrics,
- confusion-matrix interpretation,
- ROC-AUC model comparison,
- communicating machine-learning results through reports and charts.
