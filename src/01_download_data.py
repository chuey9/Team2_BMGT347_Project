"""
Step 1: Download raw daily data for the S&P 100 + SPY from Yahoo Finance.

Outputs (saved to data/raw/):
  prices_daily.csv   - split/dividend-adjusted close prices, one column per ticker
  volume_daily.csv   - daily share volume, one column per ticker
  data_coverage.csv  - first/last date and missing-day count for each ticker

Run once. Later steps load these files instead of re-downloading.
Works as a script (python src/01_download_data.py) or pasted into a Colab/Jupyter cell.
"""

import os
import time
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------- settings
# Start mid-2009 so features (moving averages, volatility) are already
# filled in by January 2010. End in early January 2026 so the last weeks
# of 2025 still have a following-Monday return. yfinance's end is exclusive.
START = "2009-06-01"
END = "2026-01-10"

RAW_DIR = os.path.join("data", "raw")
TICKER_FILE = os.path.join("data", "tickers.csv")
BENCHMARK = "SPY"
CHUNK = 25  # download in batches to avoid Yahoo rate limits


def load_tickers():
    t = pd.read_csv(TICKER_FILE)["ticker"].str.strip().str.replace(".", "-", regex=False)
    tickers = sorted(set(t))
    if BENCHMARK not in tickers:
        tickers.append(BENCHMARK)
    return tickers


def download_chunk(tickers, tries=3):
    for attempt in range(1, tries + 1):
        try:
            df = yf.download(tickers, start=START, end=END, auto_adjust=True,
                             progress=False, group_by="column", threads=True)
            if not df.empty:
                return df
        except Exception as e:
            print(f"  attempt {attempt} failed: {e}")
        time.sleep(5 * attempt)
    raise RuntimeError(f"Download failed for: {tickers}")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    tickers = load_tickers()
    print(f"Downloading {len(tickers)} tickers from {START} to {END}")

    closes, volumes = [], []
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        print(f"Batch {i // CHUNK + 1}: {batch[0]} ... {batch[-1]}")
        df = download_chunk(batch)
        closes.append(df["Close"])
        volumes.append(df["Volume"])
        time.sleep(2)

    prices = pd.concat(closes, axis=1).sort_index()
    volume = pd.concat(volumes, axis=1).sort_index()
    prices.index.name = volume.index.name = "Date"

    # Drop tickers that returned nothing (bad symbol, delisted, etc.)
    empty = [c for c in prices.columns if prices[c].isna().all()]
    if empty:
        print(f"WARNING: no data returned for {empty}. Check these symbols.")
        prices = prices.drop(columns=empty)
        volume = volume.drop(columns=empty, errors="ignore")

    prices.to_csv(os.path.join(RAW_DIR, "prices_daily.csv"))
    volume.to_csv(os.path.join(RAW_DIR, "volume_daily.csv"))

    # ------------------------------------------------------- coverage check
    # A stock with a late first date was not public (or not trading) in 2009;
    # it enters the sample once it has enough history for its features.
    rows = []
    for c in prices.columns:
        s = prices[c]
        first, last = s.first_valid_index(), s.last_valid_index()
        inside = s.loc[first:last]
        rows.append({
            "ticker": c,
            "first_date": first.date(),
            "last_date": last.date(),
            "trading_days": int(inside.notna().sum()),
            "missing_days_inside_range": int(inside.isna().sum()),
            "full_history": first <= pd.Timestamp(START) + pd.Timedelta(days=7),
        })
    cov = pd.DataFrame(rows).sort_values("first_date")
    cov.to_csv(os.path.join(RAW_DIR, "data_coverage.csv"), index=False)

    print(f"\nSaved {prices.shape[1]} tickers, {prices.shape[0]} trading days.")
    print(f"Full history since {START}: {int(cov['full_history'].sum())} tickers")
    late = cov[~cov["full_history"]]
    if len(late):
        print("Tickers that start later (enter the sample once they have enough history):")
        print(late[["ticker", "first_date"]].to_string(index=False))
    gaps = cov[cov["missing_days_inside_range"] > 0]
    if len(gaps):
        print("\nTickers with gaps inside their trading range (check these):")
        print(gaps[["ticker", "missing_days_inside_range"]].to_string(index=False))


if __name__ == "__main__":
    main()
