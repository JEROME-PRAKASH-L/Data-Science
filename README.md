# Data Cleaning & Visualization Project

> Thiranex Skill Development internship task — work on a raw dataset to clean,
> process, and visualize insights.

This project takes a deliberately messy e-commerce orders dataset and runs it
through a complete, reproducible pipeline: **generate → clean → visualize →
report**. It demonstrates the core data-preprocessing and storytelling skills
the task asks for.

## What it does

- **Handles missing values, outliers, and duplicates** (the three required cleaning tasks)
- Uses **Pandas, NumPy, Matplotlib, and Seaborn**
- Produces a **visual report** (5 charts) plus a written **findings report**

## Project structure

```
.
├── data/
│   ├── raw/sales_data_raw.csv          # messy input (auto-generated)
│   └── processed/sales_data_clean.csv  # cleaned output
├── src/
│   ├── generate_raw_data.py            # 1. create the messy raw dataset
│   ├── clean_data.py                   # 2. cleaning pipeline
│   └── visualize.py                    # 3. charts + key findings
├── reports/
│   ├── figures/                        # generated PNG charts
│   └── findings.md                     # written report of insights
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

python src/generate_raw_data.py   # creates data/raw/sales_data_raw.csv
python src/clean_data.py          # creates data/processed/sales_data_clean.csv
python src/visualize.py           # creates reports/figures/*.png + prints findings
```

Each script prints exactly what it did, so the pipeline is fully auditable.

## Cleaning steps

1. Fix data types (parse dates, coerce numerics)
2. Remove duplicate rows
3. Impute missing values (median for numeric, mode for categorical)
4. Cap outliers using the IQR rule (winsorising)
5. Standardise inconsistent text (payment method casing/whitespace)
6. Re-derive `revenue` and save the clean dataset

## Key findings

See **[reports/findings.md](reports/findings.md)** for the full write-up. Headlines:
Clothing is the top category, East is the strongest region, Credit Card is the
most-used payment method, and the typical customer is ~38 years old.
