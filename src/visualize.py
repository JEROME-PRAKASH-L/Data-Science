"""
visualize.py
------------
Step 3: turn the cleaned dataset into a visual report.

Produces five charts in reports/figures/ plus a small text summary of the
key findings that the report (reports/findings.md) refers to.

Run:  python src/visualize.py   (runs cleaning first if needed)
"""

import os

import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(ROOT, "data/processed/sales_data_clean.csv")
FIG_DIR = os.path.join(ROOT, "reports/figures")

sns.set_theme(style="whitegrid", palette="deep")


def load_clean() -> pd.DataFrame:
    if not os.path.exists(CLEAN_PATH):
        from clean_data import clean

        clean()
    return pd.read_csv(CLEAN_PATH, parse_dates=["order_date"])


def _save(fig, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def revenue_by_category(df):
    s = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=s.values, y=s.index, ax=ax, hue=s.index, legend=False)
    ax.set(title="Total Revenue by Category", xlabel="Revenue", ylabel="")
    _save(fig, "01_revenue_by_category.png")
    return s


def monthly_revenue_trend(df):
    s = df.groupby("order_month")["revenue"].sum()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(s.index, s.values, marker="o")
    ax.set(title="Monthly Revenue Trend (2025)", xlabel="Month", ylabel="Revenue")
    plt.xticks(rotation=45)
    _save(fig, "02_monthly_revenue_trend.png")
    return s


def revenue_by_region(df):
    s = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=s.index, y=s.values, ax=ax, hue=s.index, legend=False)
    ax.set(title="Revenue by Region", xlabel="Region", ylabel="Revenue")
    _save(fig, "03_revenue_by_region.png")
    return s


def payment_method_share(df):
    s = df["payment_method"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(s.values, labels=s.index, autopct="%1.1f%%", startangle=90)
    ax.set(title="Orders by Payment Method")
    _save(fig, "04_payment_method_share.png")
    return s


def age_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["customer_age"], bins=20, kde=True, ax=ax)
    ax.set(title="Customer Age Distribution (after outlier treatment)",
           xlabel="Age", ylabel="Count")
    _save(fig, "05_customer_age_distribution.png")


def main() -> None:
    df = load_clean()
    cat = revenue_by_category(df)
    monthly_revenue_trend(df)
    region = revenue_by_region(df)
    pay = payment_method_share(df)
    age_distribution(df)

    print("\n=== KEY FINDINGS ===")
    print(f"Total revenue        : {df['revenue'].sum():,.0f}")
    print(f"Total orders         : {len(df):,}")
    print(f"Avg order value      : {df['revenue'].mean():,.2f}")
    print(f"Top category         : {cat.index[0]} ({cat.iloc[0]:,.0f})")
    print(f"Top region           : {region.index[0]} ({region.iloc[0]:,.0f})")
    print(f"Most used payment    : {pay.index[0]} ({pay.iloc[0]} orders)")
    print(f"Median customer age  : {df['customer_age'].median():.0f}")


if __name__ == "__main__":
    main()
