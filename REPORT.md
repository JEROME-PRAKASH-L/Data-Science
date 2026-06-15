# Internship Project Report

**Name:** Jerome Prakash L
**Organisation:** Thiranex — Skill Development & Future Tech
**Task #1:** Data Cleaning & Visualization Project
**Submission Date:** 08 June 2026
**Tools Used:** Python · Pandas · NumPy · Matplotlib · Seaborn

---

## 1. Objective

Work on a raw dataset to **clean, process, and visualize insights** — handling
missing values, outliers, and duplicates, then presenting the key findings as a
visual report.

## 2. Dataset

A synthetic **online retail orders** dataset (year 2025), intentionally created
with real-world data problems so the cleaning process is meaningful:

- 1,040 raw rows × 9 columns
- Columns: `order_id`, `order_date`, `category`, `region`, `payment_method`,
  `quantity`, `unit_price`, `customer_age`, `revenue`

## 3. Data Cleaning Process

| Step | Problem in raw data | Action taken |
|------|--------------------|--------------|
| 1. Fix data types | Dates stored as text; numbers as objects | Parsed to `datetime` / numeric |
| 2. Duplicates | 40 duplicate order rows | Removed exact duplicates |
| 3. Missing values | 78 ages, 30 prices, 50 regions missing | Median (numeric) & mode (category) imputation |
| 4. Outliers | Impossible quantities (e.g. 1500) and ages (e.g. 200, -5) | Capped using the IQR rule |
| 5. Inconsistent text | `" UPI"`, `"cash "`, `"credit card"` | Trimmed + standardised casing |
| 6. Re-derive fields | Revenue wrong after fixes | Recomputed `revenue`, added `order_month` |

**Outcome:** 1,040 raw rows → **1,000 clean rows** with **0 missing values**
and consistent data types — ready for analysis.

## 4. Key Insights

- **Total revenue:** ≈ 767,862 from **1,000 orders**
- **Average order value:** ≈ 767.86
- **Top product category:** **Clothing** (≈ 145k), then Sports & Electronics
- **Best-performing region:** **East** (≈ 251k)
- **Most-used payment method:** **Credit Card** (315 orders)
- **Typical customer age:** 38 (median), much tighter after outlier treatment

## 5. Visualizations

| # | Chart | What it shows |
|---|-------|---------------|
| 1 | Revenue by Category | Clothing leads the categories |
| 2 | Monthly Revenue Trend | Revenue movement across 2025 |
| 3 | Revenue by Region | East is the strongest market |
| 4 | Payment Method Share | Credit Card dominates the payment mix |
| 5 | Customer Age Distribution | Cleaned, realistic age spread |

*(Chart images are in the `reports/figures/` folder.)*

## 6. What I Learned

- **Data cleaning is the foundation** — about 90% of the work happens before any
  chart is drawn.
- **Pick the right technique:** median imputation resists outliers; mode suits
  categorical data; capping (winsorising) keeps records while removing distortion.
- **Visual storytelling** communicates insights far faster than raw tables.

## 7. How to Reproduce

```bash
pip install -r requirements.txt
python src/generate_raw_data.py   # create the raw dataset
python src/clean_data.py          # clean it
python src/visualize.py           # generate charts + findings
```

---

## 8. Predictive Modeling Addendum

The repository now includes a second supervised-learning stage:

- `src/predictive_modeling.py` trains Linear Regression, Decision Tree, and
  Random Forest models.
- Regression predicts order `revenue`.
- Classification predicts whether an order is high-value.
- Evaluation outputs include model metrics, a confusion matrix, and ROC curves.

Run it with:

```bash
python src/predictive_modeling.py
```

See `reports/modeling_findings.md` for the generated modeling summary.

---

**Status:** Completed — dataset cleaned, insights visualised, predictive models
trained and evaluated.
