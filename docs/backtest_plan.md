# Step 4 portfolio backtest

The [backtest](../src/04_backtest.py) converts saved forecasts into weekly holdings and compares them with two benchmarks. Run it from the repository root with `python src/04_backtest.py`.

## Input files (already in the repo)

**`data/processed/predictions.csv`**: one row per stock per week, January 2015 to December 2025 (56,183 rows, 90 to 99 stocks per week).

| Column | Meaning |
|---|---|
| `signal_date` | Friday (or the last trading day of the week). All features use data up to this date. |
| `entry_date` | Monday close, when we trade |
| `exit_date` | The following Monday close, when we exit |
| `ticker` | Stock |
| `fwd_ret` | **Actual** return from entry to exit. This is the return the portfolio earns. |
| `fwd_up`, `fwd_beat_med` | Actual direction (1 = up; 1 = beat that week's median stock) |
| `hist_avg`, `ols`, `rf`, `gb` | **Predicted** next-week return from each return model |
| `logit_rel`, `rf_clf_rel`, `gb_clf_rel` | **Predicted** probability the stock beats the median stock |
| `always_up`, `logit`, `rf_clf`, `gb_clf` | Predicted probability the stock goes up (not useful for ranking, since nearly all are above 50%) |

**`data/processed/spy_weekly.csv`**: `spy_fwd_ret` is SPY's return over the same Monday-to-Monday weeks. Join on `signal_date`.

The Monday-close timing is already built into `fwd_ret` and `spy_fwd_ret`, so no date shifting is needed. Do not use `fwd_ret` to pick stocks; it is the future outcome.

## Portfolio rules and outputs

1. **Strategies.** For each week and each signal column (`hist_avg`, `ols`, `rf`, `gb`, `logit_rel`, `rf_clf_rel`, `gb_clf_rel`), pick the 5 stocks with the highest value. The strategy's weekly return is the simple average of those 5 stocks' `fwd_ret`.
2. **Benchmarks.**
   - Equal-weighted: average `fwd_ret` of all stocks that week
   - SPY: `spy_fwd_ret`
3. **Performance table** (`outputs/tables/backtest_performance.csv`), one row per strategy and benchmark:
   - Annualized return: `(1 + r).prod() ** (52 / n_weeks) - 1`
   - Annualized volatility: `r.std() * sqrt(52)`
   - Legacy `sharpe` field: compound annual return divided by annualized volatility. [Step 5](../src/05_verify_results.py) separately computes the conventional zero-risk-free-rate Sharpe using arithmetic weekly means.
   - Maximum drawdown: largest peak-to-trough drop in cumulative value
   - Average weekly turnover: share of the 5 holdings that change from one week to the next
   - Share of weeks beating SPY
4. **Chart** (`outputs/figures/cumulative_returns.png`): growth of $1 from January 2015 for each strategy, the equal-weighted portfolio, and SPY.
5. **Additional outputs**
   - Transaction costs: subtract 0.10% per side times the share of new names each week. The initial allocation incurs 100% turnover on both sides and is excluded from average turnover. The benchmarks have no modeled costs. See [net results](../outputs/tables/backtest_performance_net.csv).
   - [Gross results by signal year group](../outputs/tables/backtest_by_period.csv) for 2015–2019, 2020–2021 and 2022–2025.

## Context from step 3 (see `outputs/tables/`)

- Return forecasts barely beat the historical average (OOS R² between -0.4% and +0.5%).
- Direction (up/down) models do not beat "always up" (55% accuracy). They mostly predict "up".
- Relative direction (beat the median stock) models reach an AUC of about 0.507 to 0.508, only slightly above 0.5.
- The historical average has the best stock-ranking score (rank IC 0.028) and the highest compound return. Its concentrated exposure to surviving stocks limits the interpretation.

