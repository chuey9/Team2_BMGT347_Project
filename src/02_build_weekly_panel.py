"""
Step 2: Build the weekly stock panel (features + targets) from the raw daily data.

Timing rule (from instructor feedback): we know everything by Friday's close,
trade at Monday's close, and hold until the following Monday's close.

  signal date  = last trading day of week w   (usually Friday)
  entry date   = first trading day of week w+1 (usually Monday)
  exit date    = first trading day of week w+2 (the following Monday)

Every feature uses prices/volume dated on or before the signal date.
Targets use only the entry and exit prices, which are strictly after it.
If Monday is a holiday, the entry/exit moves to Tuesday; if Friday is a
holiday, the signal date moves to Thursday.

Inputs : data/raw/prices_daily.csv, data/raw/volume_daily.csv
Targets: fwd_ret       next Monday-to-Monday return
         fwd_up        1 if fwd_ret > 0 (absolute direction)
         fwd_beat_med  1 if fwd_ret beats that week's median stock (relative direction)

Outputs: data/processed/weekly_panel.csv  (one row per stock per week)
         data/processed/spy_weekly.csv    (SPY benchmark on the same schedule)
"""

import os
import numpy as np
import pandas as pd

RAW = os.path.join("data", "raw")
OUT = os.path.join("data", "processed")
BENCHMARK = "SPY"
FIRST_SIGNAL = "2010-01-01"
LAST_SIGNAL = "2025-12-31"
FEATURES = ["ret_1w", "ret_lag_1w", "ret_4w", "ret_26w",
            "px_ma50", "px_ma100", "vol_21d", "vol_63d", "volume_chg"]


def load():
    p = pd.read_csv(os.path.join(RAW, "prices_daily.csv"), index_col=0, parse_dates=True)
    v = pd.read_csv(os.path.join(RAW, "volume_daily.csv"), index_col=0, parse_dates=True)
    return p.sort_index(), v.sort_index()[p.columns]


def weekly_schedule(dates):
    """One row per week: signal (last day of week), entry and exit (first days of the next two weeks)."""
    d = pd.Series(dates, index=dates)
    wk = d.dt.to_period("W-FRI")
    g = d.groupby(wk)
    sched = pd.DataFrame({"week": g.first().index, "first_day": g.first().values,
                          "last_day": g.last().values})
    # Every calendar week must have trading days, or the "next week" logic breaks.
    assert (sched["week"].diff().iloc[1:].apply(lambda x: x.n) == 1).all(), "missing week"
    sched["signal_date"] = sched["last_day"]
    sched["entry_date"] = sched["first_day"].shift(-1)
    sched["exit_date"] = sched["first_day"].shift(-2)
    return sched.dropna()[["signal_date", "entry_date", "exit_date"]].reset_index(drop=True)


def daily_features(p, v):
    """Features computed on the daily data; each value at date t uses data up to t only."""
    r = p / p.shift(1) - 1
    v = v.where(v > 0)  # zero volume = no trading, treat as missing
    return {
        "px_ma50": p / p.rolling(50).mean() - 1,                      # price vs 50-day moving average
        "px_ma100": p / p.rolling(100).mean() - 1,                    # price vs 100-day moving average
        "vol_21d": r.rolling(21).std() * np.sqrt(252),                # 1-month annualized volatility
        "vol_63d": r.rolling(63).std() * np.sqrt(252),                # 3-month annualized volatility
        "volume_chg": v.rolling(5).mean() / v.rolling(50).mean() - 1,  # last week's volume vs 50-day avg
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    p, v = load()
    sched = weekly_schedule(p.index)

    S = p.loc[sched["signal_date"]].set_axis(sched["signal_date"])      # prices at signal dates
    E = p.loc[sched["entry_date"]].set_axis(sched["signal_date"])       # prices at entry (Monday)
    X = p.loc[sched["exit_date"]].set_axis(sched["signal_date"])        # prices at exit (next Monday)

    feats = {
        "ret_1w": S / S.shift(1) - 1,          # this week's return (Fri to Fri)
        "ret_4w": S / S.shift(4) - 1,          # last 4 weeks
        "ret_26w": S / S.shift(26) - 1,        # last 26 weeks (6-month momentum)
    }
    feats["ret_lag_1w"] = feats["ret_1w"].shift(1)   # the week before
    for name, df in daily_features(p, v).items():
        feats[name] = df.loc[sched["signal_date"]].set_axis(sched["signal_date"])

    fwd = X / E - 1                                  # target: Monday-to-Monday return

    long = pd.concat({k: f.stack(future_stack=True) for k, f in feats.items()}, axis=1)
    long["fwd_ret"] = fwd.stack(future_stack=True)
    long.index.names = ["signal_date", "ticker"]
    long = long.reset_index().merge(sched, on="signal_date")

    # Sample window: signal dates in 2010-2025.
    long = long[(long["signal_date"] >= FIRST_SIGNAL) & (long["signal_date"] <= LAST_SIGNAL)]

    spy = long[long["ticker"] == BENCHMARK][["signal_date", "entry_date", "exit_date", "fwd_ret"]]
    spy = spy.rename(columns={"fwd_ret": "spy_fwd_ret"})
    panel = long[long["ticker"] != BENCHMARK]

    # Entry rule: a stock is in the sample once every feature can be computed
    # (about 6 months of trading history, set by the 26-week return).
    before = len(panel)
    panel = panel.dropna(subset=FEATURES + ["fwd_ret"]).copy()
    panel["fwd_up"] = (panel["fwd_ret"] > 0).astype(int)
    # Relative direction: did the stock beat the median stock that week?
    # Removes the market-wide move, so it measures stock picking (base rate ~50%).
    week_median = panel.groupby("signal_date")["fwd_ret"].transform("median")
    panel["fwd_beat_med"] = (panel["fwd_ret"] > week_median).astype(int)
    cols = ["signal_date", "entry_date", "exit_date", "ticker"] + FEATURES + ["fwd_ret", "fwd_up", "fwd_beat_med"]
    panel = panel[cols].sort_values(["signal_date", "ticker"]).reset_index(drop=True)

    # ------------------------------------------------------------ checks
    assert (panel["signal_date"] < panel["entry_date"]).all()
    assert (panel["entry_date"] < panel["exit_date"]).all()
    assert panel.groupby("signal_date")["entry_date"].nunique().max() == 1
    assert not panel.duplicated(["signal_date", "ticker"]).any()

    panel.to_csv(os.path.join(OUT, "weekly_panel.csv"), index=False)
    spy.to_csv(os.path.join(OUT, "spy_weekly.csv"), index=False)

    n_wk = panel["signal_date"].nunique()
    per_wk = panel.groupby("signal_date")["ticker"].count()
    print(f"Weekly panel: {len(panel):,} stock-weeks, {panel['ticker'].nunique()} stocks, {n_wk} weeks")
    print(f"First signal {panel['signal_date'].min().date()}, last {panel['signal_date'].max().date()}")
    print(f"Stocks per week: min {per_wk.min()}, max {per_wk.max()}")
    print(f"Rows dropped for incomplete features/target: {before - len(panel):,}")
    print(f"Share of up weeks (fwd_up = 1): {panel['fwd_up'].mean():.3f}")
    print(f"Share beating the weekly median (fwd_beat_med = 1): {panel['fwd_beat_med'].mean():.3f}")
    print(f"Mean weekly fwd return: {panel['fwd_ret'].mean():.4f}, std {panel['fwd_ret'].std():.4f}")
    days = panel.drop_duplicates("signal_date")
    print("Signal weekdays:", days["signal_date"].dt.day_name().value_counts().to_dict())
    print("Entry weekdays: ", days["entry_date"].dt.day_name().value_counts().to_dict())
    print("\nFeature summary:")
    print(panel[FEATURES + ["fwd_ret"]].describe().T[["mean", "std", "min", "max"]].round(4))


if __name__ == "__main__":
    main()
