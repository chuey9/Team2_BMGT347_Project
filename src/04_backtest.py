"""
Step 4: Backtest top-5 portfolios built from the step 3 forecasts.

Each week, for each signal, hold the 5 stocks with the highest predicted value,
equally weighted. The weekly return is the average of those 5 stocks' fwd_ret.

Timing (already built into fwd_ret and spy_fwd_ret, so no date shifting here):
  signal_date  Friday close: every feature uses data up to this date
  entry_date   Monday close: we buy the 5 stocks
  exit_date    following Monday close: we sell (and rebalance into next week's 5)

Signals:
  hist_avg, ols, rf, gb               predicted next-week return
  logit_rel, rf_clf_rel, gb_clf_rel   predicted probability of beating the median stock

Benchmarks:
  equal_weight  average fwd_ret of every stock that week
  spy           spy_fwd_ret

Inputs : data/processed/predictions.csv
         data/processed/spy_weekly.csv
Outputs: outputs/tables/backtest_performance.csv
         outputs/tables/backtest_performance_net.csv     (after transaction costs)
         outputs/tables/backtest_by_period.csv
         outputs/tables/backtest_weekly_returns.csv
         outputs/figures/cumulative_returns.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRED = os.path.join("data", "processed", "predictions.csv")
SPY = os.path.join("data", "processed", "spy_weekly.csv")
TABLES = os.path.join("outputs", "tables")
FIGURES = os.path.join("outputs", "figures")

TOP_N = 5
WEEKS_PER_YEAR = 52
COST_PER_TRADE = 0.0010   # 0.10% per side, for the optional net-of-cost table
RETURN_SIGNALS = ["hist_avg", "ols", "rf", "gb"]
RELATIVE_SIGNALS = ["logit_rel", "rf_clf_rel", "gb_clf_rel"]
SIGNALS = RETURN_SIGNALS + RELATIVE_SIGNALS
PERIODS = {"2015-2019": ("2015", "2019"), "2020-2021": ("2020", "2021"),
           "2022-2025": ("2022", "2025")}


def top_n_portfolio(pred, signal, n=TOP_N):
    """Weekly return and holdings of the top-n stocks ranked by `signal`.
    Ties are broken by ticker so the result is the same on every run."""
    ranked = pred.sort_values(["signal_date", signal, "ticker"], ascending=[True, False, True])
    picks = ranked.groupby("signal_date").head(n)
    weekly_ret = picks.groupby("signal_date")["fwd_ret"].mean()
    holdings = picks.groupby("signal_date")["ticker"].apply(frozenset)
    return weekly_ret, holdings


def turnover(holdings, n=TOP_N):
    """Share of the n holdings that are new compared with last week (0 = same 5, 1 = all new).
    The first week has no previous portfolio, so it is left out of the average."""
    prev = holdings.shift(1)
    out = [np.nan if not isinstance(p, frozenset) else 1 - len(h & p) / n
           for h, p in zip(holdings, prev)]
    return pd.Series(out, index=holdings.index)


def max_drawdown(r):
    """Largest peak-to-trough fall in the value of $1 invested (a negative number)."""
    wealth = (1 + r).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.values]))[1:]
    return (wealth / peak - 1).min()


def performance(r, spy, to=None):
    n_weeks = r.count()
    ann_ret = (1 + r).prod() ** (WEEKS_PER_YEAR / n_weeks) - 1
    ann_vol = r.std() * np.sqrt(WEEKS_PER_YEAR)
    return {
        "ann_return": ann_ret,
        "ann_volatility": ann_vol,
        "sharpe": ann_ret / ann_vol,   # risk-free rate ignored
        "max_drawdown": max_drawdown(r),
        "avg_weekly_turnover": to.mean() if to is not None else np.nan,
        "pct_weeks_beat_spy": (r > spy).mean(),
        "total_growth_of_1": (1 + r).prod(),
        "n_weeks": n_weeks,
    }


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    pred = pd.read_csv(PRED, parse_dates=["signal_date", "entry_date", "exit_date"])
    spy = pd.read_csv(SPY, parse_dates=["signal_date"]).set_index("signal_date")["spy_fwd_ret"]
    weeks = pd.Index(sorted(pred["signal_date"].unique()), name="signal_date")
    spy = spy.reindex(weeks)
    assert spy.notna().all(), "SPY is missing for some prediction weeks"

    # Strategies and benchmarks: one column of weekly returns each
    rets, turnovers = {}, {}
    for s in SIGNALS:
        rets[s], holdings = top_n_portfolio(pred, s)
        turnovers[s] = turnover(holdings)
    rets["equal_weight"] = pred.groupby("signal_date")["fwd_ret"].mean()
    rets["spy"] = spy
    rets = pd.DataFrame(rets).reindex(weeks)
    rets.to_csv(os.path.join(TABLES, "backtest_weekly_returns.csv"), float_format="%.6g")

    # Performance table (before costs)
    perf = pd.DataFrame({c: performance(rets[c], rets["spy"], turnovers.get(c))
                         for c in rets.columns}).T
    perf.index.name = "strategy"
    perf.round(4).to_csv(os.path.join(TABLES, "backtest_performance.csv"))

    # Optional: after transaction costs (sell the names that leave, buy the ones that enter)
    net = {s: rets[s] - COST_PER_TRADE * 2 * turnovers[s].fillna(1.0) for s in SIGNALS}
    net["equal_weight"], net["spy"] = rets["equal_weight"], rets["spy"]
    net = pd.DataFrame(net)
    perf_net = pd.DataFrame({c: performance(net[c], net["spy"], turnovers.get(c))
                             for c in net.columns}).T
    perf_net.index.name = "strategy"
    perf_net.round(4).to_csv(os.path.join(TABLES, "backtest_performance_net.csv"))

    # Optional: annualized return and Sharpe by subperiod
    rows = []
    for label, (start, end) in PERIODS.items():
        sub = rets.loc[start:end]
        for c in sub.columns:
            p = performance(sub[c], sub["spy"])
            rows.append({"period": label, "strategy": c, "ann_return": p["ann_return"],
                         "sharpe": p["sharpe"], "max_drawdown": p["max_drawdown"]})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(TABLES, "backtest_by_period.csv"), index=False)

    # Chart: growth of $1, starting at 1.0 on the first entry date
    wealth = (1 + rets).cumprod()
    first_entry = pred["entry_date"].min()
    exit_dates = pred.groupby("signal_date")["exit_date"].first().reindex(weeks)
    wealth.index = exit_dates.values
    wealth.loc[first_entry] = 1.0
    wealth = wealth.sort_index()

    fig, ax = plt.subplots(figsize=(11, 6))
    for c in RETURN_SIGNALS:
        ax.plot(wealth.index, wealth[c], lw=1.4, label=f"Top 5: {c}")
    for c in RELATIVE_SIGNALS:
        ax.plot(wealth.index, wealth[c], lw=1.0, ls="--", label=f"Top 5: {c}")
    ax.plot(wealth.index, wealth["equal_weight"], color="black", lw=2.2, label="Equal-weighted (all stocks)")
    ax.plot(wealth.index, wealth["spy"], color="grey", lw=2.2, label="SPY")
    ax.set_yscale("log")
    ax.set_ylabel("Value of $1 invested (log scale)")
    ax.set_title("Growth of $1: top-5 strategies vs. benchmarks, 2015-2025 (before costs)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "cumulative_returns.png"), dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 140)
    print(perf.round(3).to_string())
    print("\nAfter costs (0.10% per side):")
    print(perf_net[["ann_return", "sharpe"]].round(3).to_string())


if __name__ == "__main__":
    main()
