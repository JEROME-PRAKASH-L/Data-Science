"""
clean_data.py
-------------
Step 2 of the project: take the raw messy CSV and produce a clean,
analysis-ready dataset.

Cleaning steps (each one prints what it did so the pipeline is auditable):
  1. Fix data types (parse dates, numeric coercion).
  2. Remove duplicate rows.
  3. Handle missing values (median / mode imputation).
  4. Detect and treat outliers using the IQR rule.
  5. Standardise inconsistent text (payment_method casing/whitespace).
  6. Re-derive revenue and save the cleaned file.

Run:  python src/clean_data.py
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(ROOT, "data/raw/sales_data_raw.csv")
CLEAN_PATH = os.path.join(ROOT, "data/processed/sales_data_clean.csv")


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded raw data: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    for col in ["quantity", "unit_price", "customer_age", "revenue"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    report = {}
    # Numeric -> median (robust to skew); text -> mode (most common value).
    for col in ["unit_price", "customer_age"]:
        n = int(df[col].isna().sum())
        if n:
            df[col] = df[col].fillna(df[col].median())
            report[col] = f"{n} filled with median"
    for col in ["region"]:
        n = int(df[col].isna().sum())
        if n:
            df[col] = df[col].fillna(df[col].mode()[0])
            report[col] = f"{n} filled with mode"
    print("Missing values handled:", report or "none")
    return df


def treat_outliers(df: pd.DataFrame, cols=("quantity", "customer_age")) -> pd.DataFrame:
    """Cap outliers to the IQR fences (winsorising) instead of dropping rows,
    so we keep the order but remove the distortion."""
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        n = int(mask.sum())
        if n:
            df[col] = df[col].clip(low, high)
            print(f"Capped {n} outliers in '{col}' to [{low:.1f}, {high:.1f}]")
    return df


def standardise_text(df: pd.DataFrame) -> pd.DataFrame:
    df["payment_method"] = (
        df["payment_method"].astype(str).str.strip().str.title()
    )
    # "Netbanking" -> "NetBanking" for a tidy label
    df["payment_method"] = df["payment_method"].replace({"Netbanking": "NetBanking"})
    return df


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    # Recompute revenue now that prices/quantities are clean.
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    return df


def clean() -> pd.DataFrame:
    df = load_raw()
    df = fix_types(df)
    df = drop_duplicates(df)
    df = handle_missing(df)
    df = treat_outliers(df)
    df = standardise_text(df)
    df = finalize(df)

    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nClean data saved -> {CLEAN_PATH} ({df.shape[0]} rows x {df.shape[1]} cols)")
    print("Remaining missing values:", int(df.isna().sum().sum()))
    return df


if __name__ == "__main__":
    clean()
