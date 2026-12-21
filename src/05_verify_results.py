"""Check the submitted sample and reproduce the risk comparison in Appendix B.

Run from the repository root. Reads saved files only. If the sample changes,
review the expected dimensions before treating the new run as a replication.
"""
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path("data/processed")
TABLES = Path("outputs/tables")


def verify():
    pred = pd.read_csv(DATA / "predictions.csv")
    weekly = pd.read_csv(TABLES / "backtest_weekly_returns.csv", index_col="signal_date")
    net = pd.read_csv(TABLES / "backtest_performance_net.csv", index_col="strategy")
    if len(pred) != 56183 or pred.signal_date.nunique() != 574:
        raise ValueError("Expected 56,183 stock-weeks across 574 dates")
    if pred.isna().any().any() or pred.duplicated(["signal_date", "ticker"]).any():
        raise ValueError("Missing values or duplicate forecast keys")
    if not ((pred.signal_date < pred.entry_date) & (pred.entry_date < pred.exit_date)).all():
        raise ValueError("Signal, entry and exit dates out of order")

    # The saved prediction file is rounded to six significant digits.
    errors = pd.read_csv(TABLES / "return_forecast_accuracy.csv", index_col="model")
    for model, mse in errors.MSE.items():
        np.testing.assert_allclose(((pred[model] - pred.fwd_ret) ** 2).mean(), mse,
                                   atol=1e-9, rtol=0, err_msg=model)

    returns = pd.DataFrame(index=weekly.index)
    returns["spy"] = pd.read_csv(DATA / "spy_weekly.csv", index_col="signal_date").spy_fwd_ret
    returns["equal_weight"] = pred.groupby("signal_date").fwd_ret.mean()
    cost = pd.DataFrame(0.0, index=weekly.index, columns=weekly.columns)
    for model in weekly.columns.drop(["spy", "equal_weight"]):
        ranked = pred.sort_values(["signal_date", model, "ticker"], ascending=[True, False, True])
        picks = ranked.groupby("signal_date").head(5).groupby("signal_date")
        returns[model] = picks.fwd_ret.mean()
        held = picks.ticker.apply(set).reindex(weekly.index)
        # Charge both sides on the initial allocation as in step 4.
        cost[model] = [0.002] + [0.002 * len(new - old) / 5
                                 for old, new in zip(held.iloc[:-1], held.iloc[1:])]

    gross = returns[weekly.columns]
    if len(weekly) != 574 or not weekly.index.equals(pd.Index(sorted(pred.signal_date.unique()))):
        raise ValueError("Weekly return dates do not match forecast dates")
    np.testing.assert_allclose(gross, weekly, rtol=0, atol=1e-6)
    r = gross - cost
    wealth = (1 + r).prod()
    np.testing.assert_allclose(wealth, net.loc[wealth.index, "total_growth_of_1"], atol=0.000051, rtol=0)
    sharpe = np.sqrt(52) * r.mean() / r.std()
    print("Verified forecast errors, weekly returns and ending wealth.")
    print(pd.DataFrame({"ending_value": wealth, "sharpe_rf_zero": sharpe}).round(3))


if __name__ == "__main__":
    verify()
