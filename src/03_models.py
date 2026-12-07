"""
Step 3: Expanding-window out-of-sample forecasts of weekly returns and direction.

For each test year 2015-2025:
  - Train on every stock-week whose outcome was already known before the
    test year starts (exit date on or before the first signal date of the
    year). This stops the last weeks of December from leaking into training.
  - Predict every stock-week in the test year.
  - The window expands: 2015 trains on 2010-2014, 2016 trains on 2010-2015, ...

Return models (target fwd_ret):
  hist_avg  benchmark: each stock's historical average weekly return
  ols       benchmark: linear regression on all features
  rf        random forest
  gb        gradient boosting

Direction models (target fwd_up):
  always_up  benchmark: always predict "up"
  logit      benchmark: logistic regression
  rf_clf     random forest classifier
  gb_clf     gradient boosting classifier

Relative direction models (target fwd_beat_med, did the stock beat the median stock?):
  coin_flip  benchmark: 50%
  logit_rel, rf_clf_rel, gb_clf_rel  (same models, relative target)

Inputs : data/processed/weekly_panel.csv
Outputs: data/processed/predictions.csv
         outputs/tables/return_forecast_accuracy.csv
         outputs/tables/direction_forecast_accuracy.csv
         outputs/tables/accuracy_by_year.csv
         outputs/tables/feature_importance.csv
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PANEL = os.path.join("data", "processed", "weekly_panel.csv")
PRED_OUT = os.path.join("data", "processed", "predictions.csv")
TABLES = os.path.join("outputs", "tables")
TEST_YEARS = range(2015, 2026)
SEED = 347
FEATURES = ["ret_1w", "ret_lag_1w", "ret_4w", "ret_26w",
            "px_ma50", "px_ma100", "vol_21d", "vol_63d", "volume_chg"]


def regressors():
    return {
        "ols": LinearRegression(),
        "rf": RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=200,
                                    max_features=0.5, n_jobs=-1, random_state=SEED),
        "gb": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                            min_samples_leaf=200, random_state=SEED),
    }


def classifiers():
    return {
        "logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "rf_clf": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=200,
                                         max_features=0.5, n_jobs=-1, random_state=SEED),
        "gb_clf": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                 min_samples_leaf=200, random_state=SEED),
    }


def weekly_rank_ic(df, col):
    """Average weekly Spearman correlation between predicted and actual returns across stocks.
    This measures how well a model ranks stocks, which is what the top-5 strategy needs."""
    ics = df.groupby("signal_date").apply(
        lambda g: spearmanr(g[col], g["fwd_ret"]).statistic if g[col].nunique() > 1 else np.nan)
    return ics.mean(), ics.mean() / ics.std() * np.sqrt(ics.count())


def main():
    os.makedirs(TABLES, exist_ok=True)
    panel = pd.read_csv(PANEL, parse_dates=["signal_date", "entry_date", "exit_date"])
    out, importances = [], []

    for year in TEST_YEARS:
        test = panel[panel["signal_date"].dt.year == year].copy()
        cutoff = test["signal_date"].min()
        train = panel[panel["exit_date"] <= cutoff]
        Xtr, Xte = train[FEATURES], test[FEATURES]
        print(f"{year}: train {len(train):>6,} rows (through {train['signal_date'].max().date()}), "
              f"test {len(test):>5,} rows")

        # Historical average: each stock's own mean; pooled mean if it has no history yet.
        stock_mean = train.groupby("ticker")["fwd_ret"].mean()
        test["hist_avg"] = test["ticker"].map(stock_mean).fillna(train["fwd_ret"].mean())

        for name, m in regressors().items():
            m.fit(Xtr, train["fwd_ret"])
            test[name] = m.predict(Xte)
            if name == "rf":
                importances.append(pd.Series(m.feature_importances_, index=FEATURES, name=year))

        test["always_up"] = 1.0  # probability of "up"
        for name, m in classifiers().items():
            m.fit(Xtr, train["fwd_up"])
            test[name] = m.predict_proba(Xte)[:, 1]

        # Relative direction: probability the stock beats that week's median stock.
        for name, m in classifiers().items():
            m.fit(Xtr, train["fwd_beat_med"])
            test[name + "_rel"] = m.predict_proba(Xte)[:, 1]

        out.append(test)

    pred = pd.concat(out, ignore_index=True)
    # Save only IDs, outcomes and predictions (features are already in weekly_panel.csv),
    # rounded to 6 significant digits, to keep the file under GitHub's upload limit.
    keep = ["signal_date", "entry_date", "exit_date", "ticker", "fwd_ret", "fwd_up", "fwd_beat_med",
            "hist_avg", "ols", "rf", "gb", "always_up", "logit", "rf_clf", "gb_clf",
            "logit_rel", "rf_clf_rel", "gb_clf_rel"]
    pred[keep].to_csv(PRED_OUT, index=False, float_format="%.6g")

    # ---------------------------------------------------- return accuracy
    y = pred["fwd_ret"]
    sse_bench = ((y - pred["hist_avg"]) ** 2).sum()
    rows = []
    for name in ["hist_avg", "ols", "rf", "gb"]:
        e = y - pred[name]
        ic, ic_t = weekly_rank_ic(pred, name)
        rows.append({
            "model": name,
            "MSE": (e ** 2).mean(),
            "OOS_R2_vs_hist_avg": 1 - (e ** 2).sum() / sse_bench,
            "directional_accuracy": (np.sign(pred[name]) == np.sign(y)).mean(),
            "rank_IC": ic,
            "rank_IC_tstat": ic_t,
        })
    ret_tab = pd.DataFrame(rows)
    ret_tab.to_csv(os.path.join(TABLES, "return_forecast_accuracy.csv"), index=False)

    # ------------------------------------------------- direction accuracy
    # Relative-direction models are scored by ranking within each week: the top half
    # of predicted probabilities is called "beats median". This keeps the call rate
    # at ~50% so accuracy is comparable to a coin flip.
    rank_call = lambda col: (pred.groupby("signal_date")[col].rank(pct=True) > 0.5).astype(int)
    rows = []
    specs = [("fwd_up", n, (pred[n] > 0.5).astype(int)) for n in ["always_up", "logit", "rf_clf", "gb_clf"]]
    specs += [("fwd_beat_med", "coin_flip", None)]
    specs += [("fwd_beat_med", n + "_rel", rank_call(n + "_rel")) for n in ["logit", "rf_clf", "gb_clf"]]
    for target, name, call in specs:
        y_t = pred[target]
        if call is None:  # coin flip benchmark: expected accuracy is 50%
            rows.append({"target": target, "model": name, "accuracy": 0.5, "AUC": 0.5,
                         "precision": y_t.mean(), "share_predicted_1": 0.5})
            continue
        tp = ((call == 1) & (y_t == 1)).sum()
        rows.append({
            "target": target,
            "model": name,
            "accuracy": (call == y_t).mean(),
            "AUC": roc_auc_score(y_t, pred[name]) if pred[name].nunique() > 1 else 0.5,
            "precision": tp / max(call.sum(), 1),
            "share_predicted_1": call.mean(),
        })
    dir_tab = pd.DataFrame(rows)
    dir_tab.to_csv(os.path.join(TABLES, "direction_forecast_accuracy.csv"), index=False)

    # ------------------------------------------------------- by year
    yr = pred.assign(year=pred["signal_date"].dt.year)
    by_year = yr.groupby("year").apply(lambda g: pd.Series({
        "actual_up_share": g["fwd_up"].mean(),
        "logit_acc": ((g["logit"] > 0.5) == g["fwd_up"]).mean(),
        "rf_clf_acc": ((g["rf_clf"] > 0.5) == g["fwd_up"]).mean(),
        "gb_clf_acc": ((g["gb_clf"] > 0.5) == g["fwd_up"]).mean(),
        "logit_rel_AUC": roc_auc_score(g["fwd_beat_med"], g["logit_rel"]),
        "rf_rel_AUC": roc_auc_score(g["fwd_beat_med"], g["rf_clf_rel"]),
        "gb_rel_AUC": roc_auc_score(g["fwd_beat_med"], g["gb_clf_rel"]),
        "ols_R2": 1 - ((g["fwd_ret"] - g["ols"]) ** 2).sum() / ((g["fwd_ret"] - g["hist_avg"]) ** 2).sum(),
        "rf_R2": 1 - ((g["fwd_ret"] - g["rf"]) ** 2).sum() / ((g["fwd_ret"] - g["hist_avg"]) ** 2).sum(),
        "gb_R2": 1 - ((g["fwd_ret"] - g["gb"]) ** 2).sum() / ((g["fwd_ret"] - g["hist_avg"]) ** 2).sum(),
    }))
    by_year.to_csv(os.path.join(TABLES, "accuracy_by_year.csv"))

    imp = pd.concat(importances, axis=1)
    imp["average"] = imp.mean(axis=1)
    imp.sort_values("average", ascending=False).to_csv(os.path.join(TABLES, "feature_importance.csv"))

    pd.set_option("display.width", 140)
    print(f"\nOut-of-sample predictions: {len(pred):,} stock-weeks, "
          f"{pred['signal_date'].min().date()} to {pred['signal_date'].max().date()}")
    print("\nReturn forecasts:")
    print(ret_tab.round(5).to_string(index=False))
    print("\nDirection forecasts:")
    print(dir_tab.round(4).to_string(index=False))
    print("\nBy year:")
    print(by_year.round(4).to_string())
    print("\nRandom forest feature importance (average across years):")
    print(imp["average"].sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
