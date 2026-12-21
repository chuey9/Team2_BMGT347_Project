# Can machine learning forecast weekly stock returns?

**BMGT347 · Team 2 · University of Maryland · Fall 2026**
Ryan Saitta (team lead), Conor Huey, Ryan Thompson and Rick Sun · Professor Gao

We tested whether random forest and gradient boosting could improve on simple weekly return forecasts and whether buying their five highest-ranked stocks rewarded investors for extra risk and trading.

**The main finding:** OLS had the lowest forecast error. Both tree portfolios earned higher compound returns than SPY after trading costs, but SPY and the equal-weight portfolio earned more per unit of risk.

[Forecast results](outputs/tables/return_forecast_accuracy.csv) · [Gross performance](outputs/tables/backtest_performance.csv) · [After costs](outputs/tables/backtest_performance_net.csv) · [AI workflow](docs/ai_workflow_log.md) · [Run the dashboard](#run-quantterminal)

## Results from 574 holding weeks

| Portfolio | Gross annual return | Net annual return | Weekly turnover | Annualized Sharpe¹ |
|---|---:|---:|---:|---:|
| Historical average | 40.17% | 40.11% | 0.24% | 1.151 |
| OLS | 31.04% | 24.61% | 48.38% | 0.797 |
| Random forest | 28.80% | 22.57% | 47.82% | 0.782 |
| Gradient boosting | 29.02% | 21.25% | 59.86% | 0.766 |
| Equal weight | 16.78% | — | — | 0.985 |
| SPY | 13.65% | — | — | 0.831 |

¹ [Step 5](src/05_verify_results.py) computes the annualized Sharpe as `sqrt(52) * mean(weekly returns) / std(weekly returns)` using a zero risk-free rate and sample standard deviation. Top-five portfolios include costs. The two benchmarks are gross. The original step 4 CSV column named `sharpe` uses **compound annual return divided by annualized volatility** (R/V in the report). Both methods rank these six portfolios in the same order.

![Growth of $1 before costs for the top-five portfolios and benchmarks](outputs/figures/cumulative_returns.png)

**Why the historical average stands out.** Tesla and Netflix were each held for all 574 weeks. The stock list reflects S&P 100 membership at data collection, so it excludes former constituents. This survivorship bias and the concentration in a few winners limit what the backtest tells us about future returns.

## Reproduce the analysis

Use Python 3.11 or 3.12. Run these commands from a terminal.

```bash
git clone https://github.com/chuey9/Team2_BMGT347_Project.git
cd Team2_BMGT347_Project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1` in place of the source command.

**Quick check.** Run `python src/05_verify_results.py` from the repository root. It reads the saved files, checks dates and unique stock-week keys, recomputes MSE, reconstructs weekly returns and checks ending wealth. It prints the conventional Sharpe ratios without changing any files.

**Rebuild the historical results.** The following commands overwrite generated files. For just the backtest, start at step 4 with the saved forecasts.

```bash
python src/02_build_weekly_panel.py
python src/03_models.py
python src/04_backtest.py
python src/05_verify_results.py
```

The [raw data](data/raw) are included. Only run `python src/01_download_data.py` before step 2 if you want to replace them with a fresh Yahoo Finance download. Vendor revisions, ticker coverage and library versions can change results. Step 5 checks the original sample dimensions.

## Research design

- **Data.** Yahoo Finance via yfinance supplied adjusted closing prices and trading volume for 99 stocks plus SPY. BK returned no usable data. The [weekly panel](data/processed/weekly_panel.csv) contains 80,641 observations across 834 signal weeks from 2010 through 2025. We excluded rows missing a feature or holding return and treated nonpositive volume as missing.
- **Nine signals.** Current and previous one-week returns, four- and 26-week returns, price relative to 50- and 100-day averages, 21- and 63-day annualized volatility, and five-day average volume relative to its 50-day average.
- **Timing.** We rank stocks at the last close of each week, enter at the first close of the next week and exit at the first close one week later. This handles market holidays. The final signal was December 26, 2025 and the final exit was January 5, 2026.
- **Validation.** The first training window covered 2010–2014. We refit annually through 2025, using only outcomes known by the first signal of each test year. The [forecast file](data/processed/predictions.csv) contains 56,183 out-of-sample stock-weeks.
- **Forecasts.** OLS reduced mean squared error by 0.51% relative to historical averages. Random forest reduced it by 0.29% and boosting increased it by 0.40%. No [direction classifier](outputs/tables/direction_forecast_accuracy.csv) beat always predicting a gain (55.2%). Random forest classified above-median returns correctly 50.9% of the time.
- **Portfolio.** We assign 20% to each of the five highest forecasts. The [backtest](docs/backtest_plan.md) also evaluates three above-median probability rankings. Costs are 0.10% per side on replaced names. Trading to restore weights in retained names is omitted.

[Annual forecast accuracy](outputs/tables/accuracy_by_year.csv) · [Feature importance](outputs/tables/feature_importance.csv) · [Weekly returns](outputs/tables/backtest_weekly_returns.csv) · [Subperiod results](outputs/tables/backtest_by_period.csv)

## Run QuantTerminal

With the virtual environment active, start in the repository root. Launch from the dashboard directory to load its Streamlit theme.

```bash
cd "src/terminal dashboard"
python -m streamlit run app.py
```

Choose at least five tickers and more than five years of history, then click **LOAD DATA & RUN ANALYSIS**. The [dashboard](src/terminal%20dashboard/app.py) downloads live Yahoo Finance history and uses Friday-to-Friday targets, weekly refits and its own indicators. Use steps 2–5 above to reproduce the paper’s Monday-to-Monday experiment.
