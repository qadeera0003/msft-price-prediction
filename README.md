# Predicting Microsoft (MSFT) Stock Prices
6BUIS017W CRM & CM with Business Intelligence – Individual Coursework, Task A
Fathima Zivar (W2120530)

## Overview
Predicts the next trading day's MSFT adjusted closing price using a linear regression
(MA20, MA50) and a random forest (MA20, EMA20, MA50, RSI), compared against a naive
baseline (tomorrow = today).

## Data
- Source: Yahoo Finance, via the yfinance Python library
- Extraction date: 17 December 2026
- Date range: 4 January 2021 – 31 December 2025 (1,255 trading days)
- Price field: Adjusted close
- Target: next trading day's adjusted close
- Files: `data/msft_raw_2021_2025.csv` (raw download), `data/msft_features.csv` (features and target)

## Method
- Features: MA20, MA50, EMA20 (span 20, adjust=False), RSI (14, Wilder smoothing)
- Split: chronological 80/20, training 16 Mar 2021 – 14 Jan 2025 (964 rows),
  test 15 Jan 2025 – 30 Dec 2025 (241 rows)
- Random forest tuned with GridSearchCV + TimeSeriesSplit(5) on training data only
- Random seed: 42

## Results (test period)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naive | 4.48 | 6.52 | 0.983 |
| Linear regression (MA20, MA50) | 11.47 | 15.23 | 0.910 |
| Random forest tuned (4 features) | 42.21 | 50.48 | 0.009 |

Full comparison: `outputs/model_comparison.csv`

## How to run
1. Open `MSFT_Task_A.ipynb` in Google Colab.
2. Select Runtime → Run all.
3. To reproduce the exact results, upload `data/msft_raw_2021_2025.csv` to Colab and replace
   the download line in the data extraction cell with:
   ```python
   raw = pd.read_csv("msft_raw_2021_2025.csv", index_col="Date", parse_dates=True)
   ```
   Yahoo re-adjusts historical prices when new dividends are paid, so a fresh download
   may give slightly different values.

## Environment
Google Colab, Python 3.13.18. Package versions in `requirements.txt`.
