# ML Stock Return Forecasting: BMGT347 Team 2

**Team:** Ryan Saitta (team lead), Conor Huey, Ryan Thompson, Rick Sun

**Course:** BMGT347 Quantitative Financial Analysis, Professor Gao, University of Maryland, Fall 2026

## Research question

Can a financial analytics platform integrating historical market data, technical indicators, and machine-learning models improve stock return forecasting and investment strategy performance relative to traditional benchmarks?

## Data

- **Source:** Yahoo Finance via the `yfinance` Python library (split- and dividend-adjusted daily closes and volume)
- **Universe:** current S&P 100 members (99 stocks; BK excluded because Yahoo returned no data), plus SPY as the market benchmark
- **Sample:** signal weeks from January 2010 to December 2025 (834 weeks, 80,641 stock-weeks)

## Timing (no look-ahead)

Features use data through Friday's close. We trade at Monday's close and hold until the following Monday's close. Holidays shift the dates to the nearest trading day.

## Features and targets

| Feature | Definition |
|---|---|
| `ret_1w`, `ret_lag_1w` | This week's and last week's return (Friday to Friday) |
| `ret_4w`, `ret_26w` | 4-week and 26-week return |
| `px_ma50`, `px_ma100` | Price relative to its 50- and 100-day moving average |
| `vol_21d`, `vol_63d` | 1-month and 3-month annualized volatility |
| `volume_chg` | Last week's average volume relative to the 50-day average |

Targets: `fwd_ret` (next Monday-to-Monday return), `fwd_up` (1 if that return is positive), and `fwd_beat_med` (1 if the stock beat that week's median stock).

## Methodology

Expanding-window out-of-sample forecasts starting in 2015 (initial training window: 2010 to 2014).

- **Return models:** historical average and OLS (benchmarks) vs. random forest and gradient boosting
- **Direction models:** always-up and logistic regression (benchmarks) vs. random forest and gradient boosting classifiers
- **Relative direction models:** coin flip and logistic regression (benchmarks) vs. random forest and gradient boosting classifiers, predicting whether a stock beats the weekly median
- **Strategy:** each week, hold the 5 stocks with the highest predicted return, equally weighted; compared with an equal-weighted portfolio of all stocks and SPY

## Repository structure

```
data/
  tickers.csv              S&P 100 ticker list
  raw/                     daily prices, volume, coverage report (step 1)
  processed/               weekly panel, SPY benchmark (step 2), model predictions (step 3)
src/
  01_download_data.py      downloads raw data from Yahoo Finance
  02_build_weekly_panel.py builds weekly features and targets
  03_models.py             expanding-window forecasts and accuracy tables
outputs/
  tables/                  forecast accuracy, accuracy by year, feature importance
docs/
  backtest_plan.md         step 4 backtest specification
```

## How to reproduce

```
pip install -r requirements.txt
python src/01_download_data.py
python src/02_build_weekly_panel.py
python src/03_models.py
```

Run from the repository root. Step 1 needs internet access; later steps read the saved files.
