"""
generate_raw_data.py
--------------------
Creates a deliberately *messy* raw dataset so the cleaning pipeline has
something realistic to work on: missing values, duplicates, outliers,
inconsistent text formatting and wrong data types.

This makes the whole project reproducible -- anyone can regenerate the
exact same raw file with `python src/generate_raw_data.py`.

Dataset theme: online retail orders (e-commerce).
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)   # fixed seed -> reproducible "mess"
N = 1000                          # number of base records

CATEGORIES = ["Electronics", "Clothing", "Home", "Books", "Toys", "Sports"]
REGIONS = ["North", "South", "East", "West"]
# Note the deliberately inconsistent casing / whitespace below -- the
# cleaning step has to normalise these.
PAYMENTS = ["Credit Card", "credit card", " UPI", "UPI", "Cash", "cash ", "NetBanking"]


def build_dataframe() -> pd.DataFrame:
    start = pd.Timestamp("2025-01-01")
    order_dates = start + pd.to_timedelta(RNG.integers(0, 365, N), unit="D")

    quantity = RNG.integers(1, 6, N).astype(float)
    unit_price = np.round(RNG.uniform(5, 500, N), 2)

    df = pd.DataFrame(
        {
            "order_id": np.arange(1000, 1000 + N),
            "order_date": order_dates,
            "category": RNG.choice(CATEGORIES, N),
            "region": RNG.choice(REGIONS, N),
            "payment_method": RNG.choice(PAYMENTS, N),
            "quantity": quantity,
            "unit_price": unit_price,
            "customer_age": RNG.normal(38, 12, N).round(0),
        }
    )
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    return df


def make_it_messy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1) Missing values scattered across a few columns
    for col, frac in [("customer_age", 0.08), ("region", 0.05), ("unit_price", 0.03)]:
        idx = RNG.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan
    # revenue must be recomputed where unit_price went missing
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # 2) Outliers -- a handful of absurd quantities / ages
    out_idx = RNG.choice(df.index, size=12, replace=False)
    df.loc[out_idx[:6], "quantity"] = RNG.integers(500, 2000, 6)
    df.loc[out_idx[6:], "customer_age"] = RNG.choice([-5, 0, 130, 200], 6)

    # 3) Duplicate rows (full duplicates of existing orders)
    dups = df.sample(40, random_state=1)
    df = pd.concat([df, dups], ignore_index=True)

    # 4) Wrong dtype: store order_date as plain strings
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")

    # 5) Shuffle so duplicates aren't all at the bottom
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


def main() -> None:
    import os

    df = make_it_messy(build_dataframe())
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(root, "data/raw"), exist_ok=True)
    out = os.path.join(root, "data/raw/sales_data_raw.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} messy rows -> {out}")


if __name__ == "__main__":
    main()
