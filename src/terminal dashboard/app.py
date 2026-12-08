from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "sma20_gap", "sma50_gap",
    "volume_change_5d", "volatility_20d", "rsi_14"
]
MODELS = ["Historical Average", "OLS", "Random Forest", "Gradient Boosting"]


@st.cache_data(ttl=3600, show_spinner=False)
def download_prices(tickers, start_date):
    prices = {}
    for ticker in tickers:
        try:
            df = yf.download(
                ticker, start=start_date, auto_adjust=True,
                progress=False, threads=False
            )
        except Exception:
            continue
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()].copy()
        df.columns = [str(c).title() for c in df.columns]
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in required):
            continue
        df = df[required].dropna(subset=["Close"])
        df.index = pd.DatetimeIndex(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        if not df.empty:
            prices[ticker] = df.sort_index()
    return prices


def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_weekly_panel(prices):
    parts = []
    for ticker, daily in prices.items():
        df = daily.copy().sort_index()
        close = df["Close"]
        daily_ret = close.pct_change()
        df["ret_1d"] = daily_ret
        df["ret_5d"] = close.pct_change(5)
        df["ret_20d"] = close.pct_change(20)
        df["sma20_gap"] = close / close.rolling(20).mean() - 1
        df["sma50_gap"] = close / close.rolling(50).mean() - 1
        df["volume_change_5d"] = df["Volume"].pct_change(5)
        df["volatility_20d"] = daily_ret.rolling(20).std() * np.sqrt(252)
        df["rsi_14"] = rsi(close)
        weekly = df[FEATURES + ["Close"]].resample("W-FRI").last()
        weekly["Target"] = weekly["Close"].shift(-1) / weekly["Close"] - 1
        weekly["Ticker"] = ticker
        weekly["Date"] = weekly.index
        weekly = weekly.replace([np.inf, -np.inf], np.nan)
        weekly = weekly.dropna(subset=FEATURES)
        parts.append(weekly.reset_index(drop=True))
    if not parts:
        return pd.DataFrame()
    panel = pd.concat(parts, ignore_index=True)
    panel["Date"] = pd.to_datetime(panel["Date"])
    return panel.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def new_models():
    return {
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, max_depth=5, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=60, learning_rate=0.03, max_depth=2,
            loss="huber", random_state=42
        ),
    }


def fit_predict(train, test):
    x_train, y_train = train[FEATURES], train["Target"]
    x_test = test[FEATURES]
    result = {"Historical Average": np.repeat(y_train.mean(), len(test))}
    for name, model in new_models().items():
        model.fit(x_train, y_train)
        result[name] = model.predict(x_test)
    return result


@st.cache_data(show_spinner=False)
def walk_forward(panel, initial_years=5):
    clean = panel.dropna(subset=FEATURES + ["Target"]).copy()
    dates = sorted(pd.to_datetime(panel["Date"].dropna().unique()))
    if not dates:
        return pd.DataFrame()
    first = pd.Timestamp(dates[0])
    results = []
    for current in dates:
        current = pd.Timestamp(current)
        if current - first < pd.Timedelta(days=365 * initial_years):
            continue
        train = clean[clean["Date"] < current]
        test = clean[clean["Date"] == current]
        if len(train) < 100 or test.empty:
            continue
        try:
            preds = fit_predict(train, test)
        except Exception:
            continue
        out = test[["Date", "Ticker", "Target"]].rename(columns={"Target": "Actual"}).copy()
        for name, values in preds.items():
            out[name] = values
        results.append(out)
    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True).sort_values(["Date", "Ticker"])


@st.cache_data(show_spinner=False)
def latest_forecasts(panel):
    train = panel.dropna(subset=FEATURES + ["Target"]).copy()
    latest = panel.sort_values("Date").groupby("Ticker", as_index=False).tail(1).dropna(subset=FEATURES)
    if len(train) < 100 or latest.empty:
        return pd.DataFrame()
    try:
        preds = fit_predict(train, latest)
    except Exception:
        return pd.DataFrame()
    out = latest[["Date", "Ticker"]].copy()
    for name, values in preds.items():
        out[name] = values
    return out.sort_values("Ticker")


def forecast_metrics(preds):
    rows = []
    for name in MODELS:
        if preds.empty:
            continue
        valid = preds[["Actual", name]].dropna()
        if valid.empty:
            continue
        actual, predicted = valid["Actual"].to_numpy(), valid[name].to_numpy()
        rows.append({
            "Model": name,
            "MSE": mean_squared_error(actual, predicted),
            "MAE": mean_absolute_error(actual, predicted),
            "Directional Accuracy": np.mean(np.sign(actual) == np.sign(predicted))
        })
    return pd.DataFrame(rows)


def make_backtest(preds, model_name, top_n=5):
    if preds.empty:
        return pd.DataFrame()
    data = preds.dropna(subset=["Actual", model_name]).copy()
    selected = []
    for dt, group in data.groupby("Date"):
        winners = group.nlargest(top_n, model_name)
        if not winners.empty:
            selected.append({
                "Date": dt,
                "Strategy Return": winners["Actual"].mean(),
                "Selected Stocks": ", ".join(winners["Ticker"].astype(str))
            })
    strategy = pd.DataFrame(selected).sort_values("Date")
    if strategy.empty:
        return pd.DataFrame()
    asset_returns = data.pivot(index="Date", columns="Ticker", values="Actual").sort_index()
    asset_returns = asset_returns.dropna(axis=1, how="any")
    if asset_returns.empty:
        return pd.DataFrame()
    asset_wealth = (1 + asset_returns).cumprod()
    bh_wealth = asset_wealth.mean(axis=1)
    bh_returns = bh_wealth.pct_change()
    bh_returns.iloc[0] = bh_wealth.iloc[0] - 1
    out = strategy.merge(
        bh_returns.rename("Buy & Hold Return").reset_index(),
        on="Date", how="inner"
    ).sort_values("Date")
    out["Strategy Wealth"] = (1 + out["Strategy Return"]).cumprod()
    out["Buy & Hold Wealth"] = (1 + out["Buy & Hold Return"]).cumprod()
    return out.reset_index(drop=True)


def summarize_returns(returns):
    r = pd.Series(returns).dropna()
    if r.empty:
        return {}
    wealth = (1 + r).cumprod()
    vol = r.std(ddof=1) * np.sqrt(52) if len(r) > 1 else np.nan
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(52) if len(r) > 1 and r.std(ddof=1) else np.nan
    drawdown = (wealth / wealth.cummax() - 1).min()
    ann_return = wealth.iloc[-1] ** (52 / len(r)) - 1 if wealth.iloc[-1] > 0 else np.nan
    return {
        "Total Return": wealth.iloc[-1] - 1,
        "Annualized Return": ann_return,
        "Annualized Volatility": vol,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown
    }


def pct(value):
    return "N/A" if pd.isna(value) else f"{value:.2%}"


# ------------------------------ APP UI ------------------------------
st.set_page_config(page_title="QuantTerminal", page_icon="📈", layout="wide")
st.markdown("""
<style>
.stApp {background:#0b1119;color:#e7edf5;}
[data-testid="stSidebar"] {background:#101925;}
[data-testid="stMetric"] {background:#121e2b;border:1px solid #263548;padding:12px;border-radius:8px;}
.terminal-title {color:#f2a900;font-weight:800;letter-spacing:1px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="terminal-title">▮ QUANTTERMINAL</h1>', unsafe_allow_html=True)
st.caption("Financial analytics • Machine-learning forecasts • Strategy research")

with st.sidebar:
    st.markdown("## Terminal Controls")
    ticker_text = st.text_area(
        "Research universe (comma-separated)",
        "AAPL, MSFT, NVDA, AMZN, META, GOOGL, TSLA, JPM, COST, AVGO",
        height=90
    )
    tickers = tuple(dict.fromkeys(
        x.strip().upper() for x in ticker_text.replace("\n", ",").split(",") if x.strip()
    ))
    if not tickers:
        tickers = ("AAPL",)
    selected = st.selectbox("Selected equity", tickers)
    start = st.date_input("Historical data begins", date(2015, 1, 1))
    if st.button("LOAD DATA & RUN ANALYSIS", type="primary", use_container_width=True):
        st.session_state["run_analysis"] = True
    st.divider()
    st.caption("Historical data: Yahoo Finance via yfinance")
    st.caption("Forecast horizon: next trading week")
    st.caption("Educational research prototype — not investment advice.")

if len(tickers) < 5:
    st.warning("Enter at least five tickers for the proposed top-five-stock strategy.")
    st.stop()
if not st.session_state.get("run_analysis", False):
    st.info("Choose your ticker universe and start date, then click LOAD DATA & RUN ANALYSIS.")
    st.stop()

with st.spinner("Downloading historical market data..."):
    prices = download_prices(tickers, start.isoformat())
if not prices:
    st.error("No price data was returned. Check the ticker symbols and try again.")
    st.stop()
if selected not in prices:
    selected = list(prices)[0]
if len(prices) < 5:
    st.warning("Fewer than five tickers returned data. Add valid symbols before running the portfolio test.")

with st.spinner("Calculating indicators and building weekly data..."):
    panel = build_weekly_panel(prices)
if panel.empty:
    st.error("Not enough data to calculate the technical indicators.")
    st.stop()

with st.spinner("Running expanding-window models. The first run may take a few minutes..."):
    predictions = walk_forward(panel, 5)
    latest = latest_forecasts(panel)

tabs = st.tabs(["MARKET OVERVIEW", "STOCK ANALYSIS", "FORECASTING", "BACKTESTING"])

with tabs[0]:
    st.subheader("Market Overview")
    rows = []
    for ticker, df in prices.items():
        close = df["Close"].dropna()
        if close.empty:
            continue
        rows.append({
            "Ticker": ticker,
            "Last Price": close.iloc[-1],
            "Daily Change": close.pct_change().iloc[-1],
            "52W High": close.tail(252).max(),
            "52W Low": close.tail(252).min(),
            "Last Data Date": close.index[-1].strftime("%Y-%m-%d")
        })
    market = pd.DataFrame(rows).sort_values("Ticker")
    left, right = st.columns([1.4, 1])
    with left:
        st.dataframe(market.style.format({
            "Last Price": "${:,.2f}", "Daily Change": "{:+.2%}",
            "52W High": "${:,.2f}", "52W Low": "${:,.2f}"
        }), use_container_width=True, hide_index=True)
    with right:
        chart = go.Figure(go.Bar(
            x=market["Ticker"], y=market["Daily Change"] * 100,
            marker_color=["#20c997" if x >= 0 else "#ef5350" for x in market["Daily Change"].fillna(0)]
        ))
        chart.update_layout(template="plotly_dark", title="Daily Price Change (%)", height=340)
        st.plotly_chart(chart, use_container_width=True)
    st.caption(f"{len(prices)} securities loaded. Data begins {start.isoformat()}.")

with tabs[1]:
    st.subheader(f"{selected} — Stock Analysis")
    df = prices[selected].copy().dropna(subset=["Close"])
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    daily_ret = df["Close"].pct_change()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Price", f"${df['Close'].iloc[-1]:,.2f}", pct(daily_ret.iloc[-1]))
    c2.metric("52-Week High", f"${df['Close'].tail(252).max():,.2f}")
    c3.metric("52-Week Low", f"${df['Close'].tail(252).min():,.2f}")
    c4.metric("20-Day Annualized Volatility", pct(daily_ret.tail(20).std() * np.sqrt(252)))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color="#20c997", decreasing_line_color="#ef5350"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="SMA 20", line=dict(color="#f2a900")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="SMA 50", line=dict(color="#27c2d1")), row=1, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color="#53677f"), row=2, col=1)
    fig.update_layout(template="plotly_dark", height=620, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Adjusted historical prices. Indicators are calculated by this application.")

with tabs[2]:
    st.subheader("Weekly Return Forecasting")
    st.caption("Predictions estimate the next week's return from information available at the feature date.")
    selected_forecast = latest[latest["Ticker"] == selected] if not latest.empty else pd.DataFrame()
    if selected_forecast.empty:
        st.warning("No latest forecast could be generated for this ticker.")
    else:
        row = selected_forecast.iloc[0]
        cols = st.columns(4)
        for col, name in zip(cols, MODELS):
            col.metric(name, pct(row[name]))
        st.caption(f"Feature date: {pd.Timestamp(row['Date']).date()}")
    st.divider()
    st.subheader("Out-of-Sample Forecast Accuracy")
    if predictions.empty:
        st.warning("No walk-forward forecasts were produced. Check that your sample covers at least five years.")
    else:
        metric_rows = []
        for name in MODELS:
            valid = predictions[["Actual", name]].dropna()
            if valid.empty:
                continue
            actual, forecast = valid["Actual"].to_numpy(), valid[name].to_numpy()
            metric_rows.append({
                "Model": name,
                "MSE": mean_squared_error(actual, forecast),
                "MAE": mean_absolute_error(actual, forecast),
                "Directional Accuracy": np.mean(np.sign(actual) == np.sign(forecast))
            })
        metric_df = pd.DataFrame(metric_rows)
        st.dataframe(metric_df.style.format({
            "MSE": "{:.6f}", "MAE": "{:.3%}", "Directional Accuracy": "{:.1%}"
        }), use_container_width=True, hide_index=True)
    st.caption("Expanding-window validation with an initial five-year training period.")

with tabs[3]:
    st.subheader("Investment Strategy Backtesting")
    st.write("Each week, the strategy equally weights the stocks with the highest predicted next-week returns.")
    if predictions.empty:
        st.warning("No historical forecasts are available for backtesting.")
    else:
        model_choice = st.selectbox("Model used to rank stocks", MODELS)
        max_n = max(1, min(5, len(prices)))
        top_n = st.slider("Number of stocks selected each week", 1, max_n, max_n)
        bt = make_backtest(predictions, model_choice, top_n)
        if bt.empty:
            st.warning("Unable to calculate the backtest from the available predictions.")
        else:
            strat = summarize_returns(bt["Strategy Return"])
            bench = summarize_returns(bt["Buy & Hold Return"])
            a, b, c, d = st.columns(4)
            a.metric("Strategy Total Return", pct(strat["Total Return"]))
            b.metric("Buy & Hold Total Return", pct(bench["Total Return"]))
            c.metric("Strategy Sharpe Ratio", f"{strat['Sharpe Ratio']:.2f}" if pd.notna(strat["Sharpe Ratio"]) else "N/A")
            d.metric("Strategy Max Drawdown", pct(strat["Maximum Drawdown"]))
            curve = go.Figure()
            curve.add_trace(go.Scatter(x=bt["Date"], y=bt["Strategy Wealth"], name=f"{model_choice} Strategy",
                                       line=dict(color="#f2a900", width=2.5)))
            curve.add_trace(go.Scatter(x=bt["Date"], y=bt["Buy & Hold Wealth"], name="Equal-Weight Buy & Hold",
                                       line=dict(color="#27c2d1", width=2)))
            curve.update_layout(template="plotly_dark", title="Growth of $1", height=440,
                                yaxis_title="Portfolio Value ($)")
            st.plotly_chart(curve, use_container_width=True)
            st.dataframe(bt[["Date", "Selected Stocks", "Strategy Return", "Buy & Hold Return"]].tail(15).style.format({
                "Strategy Return": "{:+.2%}", "Buy & Hold Return": "{:+.2%}"
            }), use_container_width=True, hide_index=True)
            st.warning("This starter backtest does not yet deduct transaction costs, taxes, or slippage. "
                       "A fixed universe of currently traded securities may create survivorship bias.")

st.divider()
st.caption("QUANTTERMINAL | BMGT347 student research prototype | Historical simulations are not guarantees of future performance.")
