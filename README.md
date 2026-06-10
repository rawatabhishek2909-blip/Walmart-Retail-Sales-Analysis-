# Walmart Retail Sales Analysis & Forecasting

> **Capstone Project** — End-to-end data science pipeline covering exploratory analysis, statistical testing, and ARIMA-based sales forecasting across 45 Walmart retail outlets.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Forecasting](#forecasting)
- [Technologies Used](#technologies-used)
- [Getting Started](#getting-started)
- [Results Summary](#results-summary)
- [Business Recommendations](#business-recommendations)
- [Author](#author)

---

## Project Overview

Retail chains with multiple outlets face a persistent challenge: aligning inventory supply with fluctuating customer demand. This project addresses that problem by applying a comprehensive data science workflow to Walmart's historical weekly sales data.

The analysis is structured in two parts:

1. **Exploratory Data Analysis & Statistical Testing** — Understanding the drivers of weekly sales through correlation analysis, regression modelling, ANOVA, and visualisation of seasonal patterns.
2. **Predictive Modelling** — Deploying per-store ARIMA(1,1,1) models to forecast the next 12 weeks of sales for all 45 stores, enabling proactive inventory and resource planning.

---

## Dataset

| Attribute | Detail |
|-----------|--------|
| **Source** | Walmart Historical Sales Records via [Kaggle](https://www.kaggle.com/) |
| **Rows** | 6,435 |
| **Columns** | 8 |
| **Time Range** | 2010 – 2013 (weekly granularity) |

### Features

| Column | Type | Description |
|--------|------|-------------|
| `Store` | int | Unique store identifier (1–45) |
| `Date` | datetime | Week start date |
| `Weekly_Sales` | float | Total weekly revenue for the store |
| `Holiday_Flag` | int | Binary: `1` = holiday week, `0` = non-holiday |
| `Temperature` | float | Average regional temperature (°F) |
| `Fuel_Price` | float | Regional fuel cost ($/gallon) |
| `CPI` | float | Consumer Price Index |
| `Unemployment` | float | Regional unemployment rate (%) |

---

## Project Structure

```
walmart-sales-analysis/
│
├── walmart_project.py          # Full analysis & modelling script
├── Walmart_DataSet.csv         # Raw dataset (not tracked in Git — see note below)
├── output/
│   ├── numeric_summary_before_outlier.csv
│   ├── monthly_summary.csv
│   ├── store_performance_summary.csv
│   ├── anova_month_effect.csv
│   ├── cpi_effects_per_store.csv
│   └── analysis_summary.txt
└── README.md
```

> **Note:** The raw dataset file is not committed to this repository. Download `Walmart DataSet.csv` from [Kaggle](https://www.kaggle.com/) and place it in the project root before running the script.

---

## Methodology

### 1. Data Preprocessing

- **Column normalisation** — Stripped whitespace, lowercased, and snake_cased all column names.
- **Date parsing** — Converted date strings to `datetime64`; `NaT` values filled with a `1900-01-01` placeholder to preserve row counts during group operations.
- **Type enforcement** — All numeric columns coerced to `float64` using `pd.to_numeric(..., errors='coerce')`.

### 2. Missing Value Imputation

A two-stage median imputation strategy was applied:

1. **Within-store median** — Each missing value in a numeric column is filled with the median of that column for the same store.
2. **Global median fallback** — Any remaining `NaN` (stores with entirely missing columns) is filled with the global column median.

```python
def impute_median_by_store(df, col):
    df[col] = df.groupby('store')[col].transform(lambda s: s.fillna(s.median()))
    df[col] = df[col].fillna(df[col].median())
    return df
```

### 3. Outlier Treatment

IQR-based capping was performed **per store** on `weekly_sales` to prevent store-level extreme values from distorting aggregate analyses and model training.

```
Lower fence = Q1 − 1.5 × IQR
Upper fence = Q3 + 1.5 × IQR
```

All values outside these bounds were clipped to the fence values. A `weekly_sales_cap` column was created for downstream use.

### 4. Exploratory Data Analysis

| Analysis | Method |
|----------|--------|
| Overall sales trend | Time series line plot (capped sales aggregated by date) |
| Variable relationships | Pearson correlation heatmap |
| Seasonality | Monthly mean sales with 95% confidence intervals |
| Unemployment effect | Scatter plot with LOWESS smoothing |
| Store performance ranking | Bar chart (mean capped weekly sales per store) |

### 5. Statistical Testing

| Question | Test | Result |
|----------|------|--------|
| Does month significantly affect sales? | One-way ANOVA | p = 0.334 — **not significant** |
| Does unemployment affect sales? | OLS regression (per store) | Negative & significant for multiple stores |
| Does CPI affect sales? | OLS log-level regression (per store) | Negative & significant for key stores |
| Does temperature affect sales? | OLS quadratic regression | Non-linear; R² = 0.03 |

### 6. Predictive Modelling

An **ARIMA(1,1,1)** model was fitted independently for each of the 45 stores. The model forecasts the next 12 weeks of weekly sales and returns point estimates with 95% confidence intervals.

```python
model = ARIMA(ts, order=(1,1,1))
results = model.fit()
forecast = results.get_forecast(steps=12)
```

Model selection rationale:
- The `d=1` differencing term handles the non-stationarity visible in individual store time series.
- `p=1` and `q=1` capture short-term autoregressive and moving-average dynamics respectively.
- Given the low R² of external regressors (CPI, temperature), a univariate time series model was preferred over a multivariate approach.

---

## Key Findings

### Sales & Unemployment (Q1a)
Unemployment has a **statistically significant negative effect** on weekly sales. Stores most sensitive to rising unemployment (ordered by regression coefficient magnitude) are:

| Store | Unemployment Coefficient | p-value |
|-------|--------------------------|---------|
| 29 | −0.0861 | 0.0019 |
| 43 | −0.0778 | 0.0025 |
| 42 | −0.0558 | 0.0006 |
| 37 | −0.0263 | 0.0093 |

### Seasonality (Q1b)
Monthly sales show visible fluctuations, with relative peaks around holiday and festive months. However, the ANOVA test (p = 0.334) indicates these variations are **not statistically significant at the 5% level**, suggesting that holiday-week flags and other micro-level factors are stronger drivers than the month alone.

### Temperature Effect (Q1c)
A quadratic regression reveals a **non-linear relationship**: sales increase moderately with temperature up to a threshold, then decline at very high temperatures. The overall effect is modest, with an R² of just **0.03**, indicating that temperature alone explains only 3% of the variance in weekly sales.

### CPI Effect (Q1d)
Rising CPI has a **negative and significant** impact on weekly sales for several stores, most notably stores **13, 29, 34, 35, and 42**. As consumer purchasing power erodes with inflation, discretionary spending at these outlets declines more sharply than at others.

### Top Performing Stores (Q1e)

| Rank | Store | Mean Weekly Sales |
|------|-------|-------------------|
| 1 | 20 | ~$2.11M |
| 2 | 4 | ~$2.09M |
| 3 | 14 | ~$2.02M |
| 4 | 13 | ~$2.00M |
| 5 | 2 | ~$1.93M |
| 6 | 10 | ~$1.90M |
| 7 | 27 | ~$1.78M |
| 8 | 6 | ~$1.56M |
| 9 | 1 | ~$1.56M |
| 10 | 39 | ~$1.45M |

### Worst Performing Store & Performance Gap (Q1f)

| Metric | Value |
|--------|-------|
| **Best Store** | Store 20 — mean weekly sales ~$2.11M |
| **Worst Store** | Store 33 — mean weekly sales ~$0.26M |
| **Absolute Gap** | ~$1.85M |
| **Percentage Gap** | **87.67%** |

The near 88% gap between the best and worst store signals a substantial disparity likely driven by differences in store location, local demographics, customer footfall, and management practices.

---

## Forecasting

ARIMA(1,1,1) models were successfully fitted for all 45 stores. Each model outputs:
- **Point forecast** — predicted mean weekly sales for weeks 1–12 ahead.
- **95% confidence interval** — lower and upper bounds for each forecast week.

Visualisations produced:
- Individual store forecast charts (historical sales in blue, forecast in red, confidence band in pink).
- A combined subplot grid displaying all 45 store forecasts simultaneously for cross-store comparison.

---

## Technologies Used

| Library | Version (recommended) | Purpose |
|---------|----------------------|---------|
| `pandas` | ≥ 1.5 | Data loading, wrangling, feature engineering |
| `numpy` | ≥ 1.23 | Numerical operations, log transforms |
| `matplotlib` | ≥ 3.6 | Time series and bar chart visualisations |
| `seaborn` | ≥ 0.12 | Correlation heatmap, scatter plots |
| `statsmodels` | ≥ 0.13 | OLS regression, ANOVA, LOWESS, ARIMA |
| `scipy` | ≥ 1.9 | Statistical utilities |

---

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn statsmodels scipy
```

### Running the Analysis

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/walmart-sales-analysis.git
   cd walmart-sales-analysis
   ```

2. Download the dataset from Kaggle and place it in the project root:
   ```
   walmart-sales-analysis/
   └── Walmart DataSet.csv
   ```

3. Run the script:
   ```bash
   python walmart_project.py
   ```

   Output CSVs will be written to `./output/` and all plots will be displayed inline (or saved if you un-comment the `safe_savefig` calls).

### Running in Google Colab

Upload `Walmart DataSet.csv` to the Colab session storage and update the file path on line 23:

```python
df = pd.read_csv('/content/Walmart DataSet.csv')
```

Then run all cells sequentially.

---

## Results Summary

```
Dataset rows  : 6,435  |  Stores: 45
Best Store    : Store 20  —  Mean weekly sales (capped): $2,077,384.93
Worst Store   : Store 33  —  Mean weekly sales (capped): $259,790.44
Absolute Gap  : $1,817,594.49
Percent Gap   : 87.49%

ANOVA (month) p-value              : 0.3336  → Not significant
Unemployment regression coef       : −31,411.61  (p < 0.0001)
CPI elasticity (log-level coef)    : −165,873.45  (p < 0.0001)
Temperature linear coef            : +11,494.62
Temperature quadratic coef         : −110.49
```

---

## Business Recommendations

Based on the analytical findings, the following strategic actions are recommended:

**Unemployment-sensitive stores (29, 37, 42, 43)**
Deploy targeted discount programmes, value bundles, and promotional campaigns during periods of rising regional unemployment to sustain foot traffic and protect revenue.

**CPI-sensitive stores (13, 29, 34, 35, 42)**
Introduce private-label or budget product alternatives and communicate price-lock messaging to reassure price-conscious shoppers as inflation rises.

**Store 33 performance gap**
Conduct a root-cause audit examining location catchment area, store format, staffing levels, and local competition. The 87%+ gap relative to Store 20 suggests structural rather than cyclical underperformance.

**Holiday planning**
Although month-level ANOVA is not significant, the time series clearly shows sharp spikes around holiday weeks. Inventory buffers and staffing plans should be built specifically around these flagged weeks rather than calendar months.

**Forecasting integration**
Integrate the per-store ARIMA forecasts into the weekly procurement and logistics cycle. Given the widening confidence intervals beyond week 6, supply chain decisions more than 6 weeks out should incorporate scenario buffers.

---

## Author

**Abhishek Rawat**

---

*This project was developed as part of a Data Science Capstone programme. All analysis was conducted in Google Colab using Python.*
