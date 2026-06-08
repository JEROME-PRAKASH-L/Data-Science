# Data Cleaning & Visualization — Findings Report

**Project:** Data Cleaning & Visualization Project (Thiranex Internship)
**Dataset:** Online retail orders (synthetic, 2025) — 1,040 raw rows → 1,000 clean rows
**Tools:** Python · Pandas · NumPy · Matplotlib · Seaborn

---

## 1. The raw data problem

The raw file (`data/raw/sales_data_raw.csv`) was deliberately messy, mirroring
what real-world data looks like before analysis:

| Issue | Found | How it was handled |
|-------|-------|--------------------|
| Duplicate rows | 40 | Dropped exact duplicates |
| Missing `customer_age` | 78 | Filled with **median** |
| Missing `unit_price` | 30 | Filled with **median** (revenue recomputed) |
| Missing `region` | 50 | Filled with **mode** (most common region) |
| Outliers in `quantity` | 6 | Capped to IQR fence `[-1, 7]` |
| Outliers in `customer_age` | 16 | Capped to IQR fence `[7.5, 67.5]` |
| Wrong types / dates as text | all rows | Parsed to proper `datetime` & numeric |
| Inconsistent `payment_method` text | e.g. `" UPI"`, `"cash "`, `"credit card"` | Trimmed + Title-cased |

**Result:** a clean dataset with **0 remaining missing values** and consistent types.

## 2. Key findings (after cleaning)

- **Total revenue:** ~767,862 across **1,000 orders**
- **Average order value:** ~767.86
- **Top category:** **Clothing** (~145k), followed closely by Sports & Electronics
- **Top region:** **East** (~251k) is the strongest market
- **Most-used payment method:** **Credit Card** (315 orders)
- **Typical customer:** median age **38**, distribution tightened after outlier capping

## 3. Visual report

All charts are in `reports/figures/`:

1. `01_revenue_by_category.png` — revenue ranked by product category
2. `02_monthly_revenue_trend.png` — month-by-month revenue through 2025
3. `03_revenue_by_region.png` — regional comparison
4. `04_payment_method_share.png` — payment-mix pie chart
5. `05_customer_age_distribution.png` — customer age histogram + KDE

## 4. What I learned

- **Cleaning is most of the work.** Roughly 90% of the effort was getting the
  data trustworthy before a single chart was drawn.
- **Choose the right imputation.** Median resists outliers for numeric columns;
  mode suits categories.
- **Cap, don't always drop.** Winsorising outliers to IQR fences keeps the order
  record while removing the distortion.
- **Storytelling matters.** A ranked bar chart communicates "Clothing leads" far
  faster than a table of numbers.

---
*Reproduce everything with the three commands in the project README.*
