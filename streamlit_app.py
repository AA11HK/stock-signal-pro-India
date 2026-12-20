import logging
import math
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

st.set_page_config(
    page_title="Stock Signal Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

PALETTE = {
    "dark": {
        "bg": "#0b0e11", "card": "#151922", "hover": "#202634",
        "border": "#2a3040", "text": "#d8dbe6", "muted": "#8b93a7",
        "accent": "#2962ff", "green": "#26a69a", "red": "#ef5350",
        "amber": "#ffb74d",
    },
    "light": {
        "bg": "#f7f9fc", "card": "#ffffff", "hover": "#eef2f8",
        "border": "#dde4ef", "text": "#1b2030", "muted": "#737b8c",
        "accent": "#1a5cd6", "green": "#00897b", "red": "#d32f2f",
        "amber": "#e69500",
    },
}


def apply_theme():
    p = PALETTE[st.session_state.theme]
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] {{ font-family: Inter, sans-serif; }}
        .stApp {{ background: {p["bg"]}; color: {p["text"]}; }}
        section[data-testid="stSidebar"] {{
            background: {p["card"]}; border-right: 1px solid {p["border"]};
        }}
        .block-container {{ padding-top: 1rem; max-width: 1500px; }}
        .metric-card {{
            background: {p["card"]}; border: 1px solid {p["border"]};
            border-radius: 10px; padding: 14px; min-height: 104px;
        }}
        .metric-card:hover {{ border-color: {p["accent"]}; background: {p["hover"]}; }}
        .metric-label {{ color: {p["muted"]}; font-size: 12px; font-weight: 700;
                         text-transform: uppercase; letter-spacing: .05em; }}
        .metric-value {{ color: {p["text"]}; font-size: 26px; font-weight: 800;
                         margin-top: 6px; font-variant-numeric: tabular-nums; }}
        .metric-sub {{ color: {p["muted"]}; font-size: 12px; margin-top: 4px; }}
        .pill {{ display: inline-block; border-radius: 999px; padding: 7px 12px;
                 font-weight: 800; font-size: 13px; }}
        .pill-buy {{ background: {p["green"]}; color: white; }}
        .pill-sell {{ background: {p["red"]}; color: white; }}
        .pill-hold {{ background: {p["hover"]}; color: {p["text"]}; border: 1px solid {p["border"]}; }}
        .title {{ font-size: 26px; font-weight: 800; margin-bottom: 2px; }}
        .subtitle {{ color: {p["muted"]}; margin-bottom: 14px; }}
        [data-testid="stMetric"] {{ background: {p["card"]}; border: 1px solid {p["border"]};
                                    border-radius: 10px; padding: 10px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_theme()


NIFTY50 = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "ITC.NS", "SBIN.NS", "HINDUNILVR.NS", "LT.NS",
    "KOTAKBANK.NS", "AXISBANK.NS", "BAJFINANCE.NS", "SUNPHARMA.NS",
    "MARUTI.NS", "TITAN.NS", "TATAMOTORS.NS", "NTPC.NS", "ADANIENT.NS",
    "JSWSTEEL.NS", "WIPRO.NS", "TATASTEEL.NS", "ONGC.NS", "HCLTECH.NS",
    "ULTRACEMCO.NS", "ASIANPAINT.NS", "HDFCLIFE.NS", "BAJAJFINSV.NS",
    "M&M.NS", "COALINDIA.NS", "NESTLEIND.NS", "POWERGRID.NS",
    "CIPLA.NS", "DRREDDY.NS", "TECHM.NS", "EICHERMOT.NS",
    "APOLLOHOSP.NS", "HINDALCO.NS", "BPCL.NS", "DIVISLAB.NS",
    "GRASIM.NS", "INDUSINDBK.NS", "BRITANNIA.NS", "HEROMOTOCO.NS",
    "SBILIFE.NS", "ADANIPORTS.NS", "TATACONSUM.NS", "BEL.NS",
    "SHRIRAMFIN.NS", "TRENT.NS",
]

TF_OPTIONS = {
    "1 Month": ("1mo", "1d"),
    "3 Months": ("3mo", "1d"),
    "6 Months": ("6mo", "1d"),
    "1 Year": ("1y", "1d"),
    "2 Years": ("2y", "1d"),
    "5 Years": ("5y", "1wk"),
}


@st.cache_data(ttl=300, show_spinner=False)
def download_history(ticker, period="1y", interval="1d"):
    try:
        data = yf.download(
            ticker, period=period, interval=interval,
            auto_adjust=True, progress=False, threads=True,
        )
        if data is None or data.empty:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data.dropna(subset=["Close"])
    except Exception as exc:
        logging.warning("download_history %s: %s", ticker, exc)
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamentals(ticker):
    try:
        info = yf.Ticker(ticker).info or {}
        keys = [
            "marketCap", "trailingPE", "forwardPE", "priceToBook",
            "returnOnEquity", "returnOnAssets", "operatingMargins",
            "profitMargins", "debtToEquity", "currentRatio", "quickRatio",
            "dividendYield", "beta", "freeCashflow", "bookValue",
            "trailingEps", "earningsGrowth", "revenueGrowth",
        ]
        return {key: info.get(key) for key in keys}
    except Exception as exc:
        logging.warning("get_fundamentals %s: %s", ticker, exc)
        return {}


def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    df["BB_Middle"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["BB_Upper"] = df["BB_Middle"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Middle"] - 2 * bb_std
    df["BB_Position"] = (
        (close - df["BB_Lower"]) /
        (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
    )

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["ATR_Percent"] = df["ATR"] / close.replace(0, np.nan) * 100

    df["Volume_SMA20"] = volume.rolling(20).mean()
    df["Volume_Ratio"] = volume / df["Volume_SMA20"].replace(0, np.nan)

    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    df["Stoch_K"] = 100 * (close - low14) / (
        high14 - low14
    ).replace(0, np.nan)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    df["Return_1D"] = close.pct_change(1)
    df["Return_1M"] = close.pct_change(21)
    df["Return_3M"] = close.pct_change(63)
    df["Return_1Y"] = close.pct_change(252)
    df["High_52W"] = high.rolling(252).max()
    df["Low_52W"] = low.rolling(252).min()
    df["Volatility"] = df["Return_1D"].rolling(60).std() * np.sqrt(252) * 100
    return df


def safe_float(value, default=np.nan):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except Exception:
        return default


def run_strategy(df):
    if df.empty or len(df) < 2:
        return pd.DataFrame()

    row = df.iloc[-1]
    prev = df.iloc[-2]
    strategies = []

    def add(name, category, signal, reason, weight=1.0):
        strategies.append({
            "Strategy": name,
            "Category": category,
            "Signal": signal,
            "Reason": reason,
            "Weight": weight,
        })

    if pd.notna(row["SMA20"]) and pd.notna(row["SMA50"]) and pd.notna(prev["SMA20"]) and pd.notna(prev["SMA50"]):
        if row["SMA20"] > row["SMA50"] and prev["SMA20"] <= prev["SMA50"]:
            add("SMA 20/50 Cross", "Trend", "BUY", "Bullish crossover")
        elif row["SMA20"] < row["SMA50"] and prev["SMA20"] >= prev["SMA50"]:
            add("SMA 20/50 Cross", "Trend", "SELL", "Bearish crossover")
        else:
            add("SMA 20/50 Cross", "Trend", "HOLD",
                "Bullish" if row["SMA20"] > row["SMA50"] else "Bearish")
    if pd.notna(row["SMA50"]) and pd.notna(row["SMA200"]):
        add("SMA 50/200", "Trend",
            "BUY" if row["Close"] > row["SMA200"] and row["SMA50"] > row["SMA200"]
            else "SELL" if row["Close"] < row["SMA200"] and row["SMA50"] < row["SMA200"]
            else "HOLD",
            "Above long-term average" if row["Close"] > row["SMA200"] else "Below long-term average")
    if pd.notna(row["EMA20"]):
        add("EMA 20 Trend", "Trend",
            "BUY" if row["Close"] > row["EMA20"] else "SELL",
            f"Close {'above' if row['Close'] > row['EMA20'] else 'below'} EMA20")
    if pd.notna(row["RSI14"]):
        rsi = row["RSI14"]
        add("RSI 14", "Momentum",
            "BUY" if rsi < 30 else "SELL" if rsi > 70 else "HOLD",
            f"RSI {rsi:.1f}")
    if pd.notna(row["Stoch_K"]) and pd.notna(row["Stoch_D"]):
        k = row["Stoch_K"]
        add("Stochastic", "Momentum",
            "BUY" if k < 20 else "SELL" if k > 80 else "HOLD",
            f"%K {k:.1f}")
    if pd.notna(row["MACD"]) and pd.notna(row["MACD_Signal"]) and pd.notna(prev["MACD"]) and pd.notna(prev["MACD_Signal"]):
        if row["MACD"] > row["MACD_Signal"] and prev["MACD"] <= prev["MACD_Signal"]:
            add("MACD Cross", "Momentum", "BUY", "Bullish crossover")
        elif row["MACD"] < row["MACD_Signal"] and prev["MACD"] >= prev["MACD_Signal"]:
            add("MACD Cross", "Momentum", "SELL", "Bearish crossover")
        else:
            add("MACD Cross", "Momentum",
                "BUY" if row["MACD"] > row["MACD_Signal"] else "SELL",
                "MACD above signal" if row["MACD"] > row["MACD_Signal"] else "MACD below signal")
    if pd.notna(row["BB_Lower"]) and pd.notna(row["BB_Upper"]):
        add("Bollinger Reversion", "Mean Reversion",
            "BUY" if row["Close"] <= row["BB_Lower"] else "SELL" if row["Close"] >= row["BB_Upper"] else "HOLD",
            "At lower band" if row["Close"] <= row["BB_Lower"] else "At upper band" if row["Close"] >= row["BB_Upper"] else "Inside bands")
    if pd.notna(row["Volume_Ratio"]):
        add("Volume Breakout", "Volume",
            "BUY" if row["Volume_Ratio"] > 1.5 and row["Close"] > prev["Close"] else "SELL" if row["Volume_Ratio"] > 1.5 else "HOLD",
            f"Volume ratio {row['Volume_Ratio']:.2f}x")
    if pd.notna(row["ATR_Percent"]):
        add("ATR Volatility", "Volatility",
            "BUY" if row["Close"] > row["SMA20"] + 1.5 * row["ATR"] else "SELL" if pd.notna(row["SMA20"]) and row["Close"] < row["SMA20"] - 1.5 * row["ATR"] else "HOLD",
            f"ATR {row['ATR_Percent']:.2f}%")
    if pd.notna(row["High_52W"]) and pd.notna(row["Low_52W"]):
        add("52 Week Range", "Breakout",
            "BUY" if row["Close"] >= row["High_52W"] * 0.99 else "SELL" if row["Close"] <= row["Low_52W"] * 1.01 else "HOLD",
            "Near 52-week high" if row["Close"] >= row["High_52W"] * 0.99 else "Near 52-week low" if row["Close"] <= row["Low_52W"] * 1.01 else "Mid-range")
    if pd.notna(row["Return_1M"]):
        add("1-Month Momentum", "Momentum",
            "BUY" if row["Return_1M"] > 0.05 else "SELL" if row["Return_1M"] < -0.05 else "HOLD",
            f"{row['Return_1M']:.1%}")
    if pd.notna(row["Return_3M"]):
        add("3-Month Momentum", "Momentum",
            "BUY" if row["Return_3M"] > 0.08 else "SELL" if row["Return_3M"] < -0.08 else "HOLD",
            f"{row['Return_3M']:.1%}")
    return pd.DataFrame(strategies)


def consensus(strategies):
    if strategies.empty:
        return "HOLD", 0.0, 0, 0
    buy_weight = strategies.loc[strategies["Signal"] == "BUY", "Weight"].sum()
    sell_weight = strategies.loc[strategies["Signal"] == "SELL", "Weight"].sum()
    hold_weight = strategies.loc[strategies["Signal"] == "HOLD", "Weight"].sum()
    total = buy_weight + sell_weight + hold_weight
    net = (buy_weight - sell_weight) / total * 100 if total else 0
    buys = int((strategies["Signal"] == "BUY").sum())
    sells = int((strategies["Signal"] == "SELL").sum())
    if buys >= 5 and buy_weight > sell_weight * 1.5:
        signal = "STRONG BUY"
    elif buy_weight > sell_weight:
        signal = "BUY"
    elif sells >= 5 and sell_weight > buy_weight * 1.5:
        signal = "STRONG SELL"
    elif sell_weight > buy_weight:
        signal = "SELL"
    else:
        signal = "HOLD"
    return signal, net, buys, sells


@st.cache_data(ttl=1800, show_spinner=False)
def compute_alpha_beta(ticker, period="2y"):
    try:
        stock = download_history(ticker, period, "1d")
        bench = download_history("^NSEI", period, "1d")
        if stock is None or bench is None or len(stock) < 120:
            return None

        stock_ret = stock["Close"].pct_change().dropna()
        bench_ret = bench["Close"].pct_change().dropna()
        common = stock_ret.index.intersection(bench_ret.index)
        if len(common) < 120:
            return None
        sr = stock_ret.loc[common].tail(252)
        br = bench_ret.loc[common].tail(252)
        cov = np.cov(sr, br, ddof=1)[0][1]
        var = br.var()
        beta = cov / var if var and var > 0 else 1.0
        beta = float(np.clip(beta, -3, 5))

        stock_annual = ((1 + sr).prod() ** (252 / len(sr)) - 1) * 100
        bench_annual = ((1 + br).prod() ** (252 / len(br)) - 1) * 100
        risk_free = 6.0
        alpha = stock_annual - (risk_free + beta * (bench_annual - risk_free))

        corr = sr.corr(br)
        r2 = corr ** 2 if pd.notna(corr) else 0.0
        volatility = sr.std() * np.sqrt(252) * 100
        sharpe = (stock_annual - risk_free) / volatility if volatility > 0 else 0.0

        closes = stock["Close"].loc[common].tail(252)
        drawdown = ((closes - closes.cummax()) / closes.cummax()).min() * 100
        return {
            "alpha": round(float(alpha), 2),
            "beta": round(beta, 2),
            "sharpe": round(float(sharpe), 2),
            "r2": round(float(r2), 2),
            "stock_annual": round(float(stock_annual), 2),
            "bench_annual": round(float(bench_annual), 2),
            "max_drawdown": round(float(drawdown), 2),
            "observations": len(sr),
        }
    except Exception as exc:
        logging.warning("compute_alpha_beta %s: %s", ticker, exc)
        return None


def render_period_consensus(df, fundamentals):
    period_configs = [
        ("1D", 15, 0.05),
        ("1M", 22, 0.10),
        ("3M", 66, 0.20),
        ("6M", 132, 0.25),
        ("1Y", 264, 0.40),
    ]
    weighted = 0.0
    total_weight = 0.0
    cards = []
    for label, lookback, weight in period_configs:
        slice_df = df.tail(lookback)
        if len(slice_df) < 20:
            continue
        slice_df = add_indicators(slice_df)
        strategies = run_strategy(slice_df)
        signal, net, buys, sells = consensus(strategies)
        score = max(0.0, min(10.0, 5 + net / 20))
        weighted += score * weight
        total_weight += weight
        cards.append((label, score, signal, buys, sells))
    return weighted / total_weight if total_weight else 5.0, cards


def chart_layout(fig, title=None, height=520):
    is_dark = st.session_state.theme == "dark"
    p = PALETTE[st.session_state.theme]
    fig.update_layout(
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": p["text"], "family": "Inter, sans-serif"},
        title=title,
        height=height,
        margin={"l": 55, "r": 25, "t": 55, "b": 35},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        hovermode="x unified",
        xaxis={"gridcolor": p["border"]},
        yaxis={"gridcolor": p["border"]},
    )
    return fig


def make_candle_chart(df, ticker):
    p = PALETTE[st.session_state.theme]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25], vertical_spacing=0.04,
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color=p["green"], decreasing_line_color=p["red"],
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["SMA20"], name="SMA 20",
        line={"color": p["amber"], "width": 1.5},
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["SMA50"], name="SMA 50",
        line={"color": p["accent"], "width": 1.5},
    ), row=1, col=1)
    colors = np.where(df["Close"] >= df["Open"], p["green"], p["red"])
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker={"color": colors}, opacity=0.7,
    ), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return chart_layout(fig, f"{ticker} · Price Chart", 560)


def make_indicator_chart(df):
    p = PALETTE[st.session_state.theme]
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20], vertical_spacing=0.05,
        subplot_titles=("Price", "MACD", "RSI"),
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        increasing_line_color=p["green"], decreasing_line_color=p["red"],
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Upper"], name="BB Upper",
        line={"color": p["red"], "dash": "dash"},
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Lower"], name="BB Lower",
        line={"color": p["green"], "dash": "dash"},
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"], name="MACD",
        line={"color": p["accent"]},
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD_Signal"], name="Signal",
        line={"color": p["amber"]},
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI14"], name="RSI",
        line={"color": p["accent"]},
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color=p["red"], row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=p["green"], row=3, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    return chart_layout(fig, "Technical Indicators", 620)


@st.cache_data(ttl=1800, show_spinner=False)
def scan_ticker(ticker):
    raw = download_history(ticker, "2y", "1d")
    if raw is None or len(raw) < 80:
        return None
    df = add_indicators(raw)
    strategies = run_strategy(df)
    signal, net, buys, sells = consensus(strategies)
    row = df.iloc[-1]
    return {
        "Ticker": ticker,
        "Last Price": round(float(row["Close"]), 2),
        "Consensus": signal,
        "Net %": round(net, 1),
        "Buy": buys,
        "Sell": sells,
        "RSI": round(float(row["RSI14"]), 1) if pd.notna(row["RSI14"]) else None,
        "1M %": round(float(row["Return_1M"]) * 100, 1) if pd.notna(row["Return_1M"]) else None,
        "3M %": round(float(row["Return_3M"]) * 100, 1) if pd.notna(row["Return_3M"]) else None,
    }


def render_scanner():
    st.subheader("Nifty 50 Scanner")
    universe = st.selectbox(
        "Universe",
        ["Nifty 50", "Custom ticker list"],
        key="scanner_universe",
    )
    if universe == "Custom ticker list":
        custom = st.text_area(
            "Tickers, one per line",
            value="RELIANCE.NS\nTCS.NS\nINFY.NS",
            height=120,
        )
        tickers = [item.strip().upper() for item in custom.splitlines() if item.strip()]
    else:
        tickers = NIFTY50

    min_net = st.slider("Minimum bullish net score", -100, 100, 0, 5)
    if st.button("Run scanner", type="primary", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()
        rows = []
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(scan_ticker, ticker): ticker for ticker in tickers}
            completed = 0
            for future in as_completed(futures):
                completed += 1
                progress.progress(completed / len(futures))
                status.text(f"Scanning {completed}/{len(futures)}")
                try:
                    result = future.result()
                    if result:
                        rows.append(result)
                except Exception as exc:
                    logging.warning("scanner: %s", exc)
        progress.empty()
        status.empty()

        if not rows:
            st.warning("No scan results returned.")
            return
        result_df = pd.DataFrame(rows)
        result_df = result_df[
            (result_df["Net %"] >= min_net)
        ].sort_values(["Net %", "Buy"], ascending=False)
        if result_df.empty:
            st.info("No stocks passed the selected net score.")
        else:
            st.success(f"{len(result_df)} stocks passed")
            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True,
                height=560,
            )


def metric_card(label, value, sub="", color=None):
    value_style = f' style="color:{color}"' if color else ""
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value"{value_style}>{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def main():
    p = PALETTE[st.session_state.theme]
    with st.sidebar:
        st.markdown('<div class="title">📈 Stock Signal Pro</div>', unsafe_allow_html=True)
        if st.button("☀️ Light mode" if st.session_state.theme == "dark" else "🌙 Dark mode",
                     use_container_width=True):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()
        st.markdown("---")
        ticker_input = st.text_input(
            "Stock ticker",
            value=st.session_state.get("ticker", "RELIANCE.NS"),
            help="Use NSE or BSE Yahoo Finance suffixes, for example RELIANCE.NS",
        ).strip().upper()
        if ticker_input:
            st.session_state.ticker = ticker_input
        timeframe = st.selectbox("Timeframe", list(TF_OPTIONS.keys()), index=3)
        st.markdown("---")
        st.caption("Live market data supplied by Yahoo Finance.")

    ticker = st.session_state.get("ticker", "RELIANCE.NS")
    period, interval = TF_OPTIONS[timeframe]
    st.markdown('<div class="title">Stock Signal Pro</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Technical consensus, period scoring, alpha/beta and staged scanning</div>',
        unsafe_allow_html=True,
    )

    with st.spinner(f"Loading {ticker}..."):
        raw = download_history(ticker, period, interval)
    if raw is None or len(raw) < 30:
        st.error(f"Could not load sufficient market data for {ticker}.")
        return

    df = add_indicators(raw)
    strategies = run_strategy(df)
    signal, net, buys, sells = consensus(strategies)
    last = df.iloc[-1]
    previous = df.iloc[-2]
    price = float(last["Close"])
    change = (price / float(previous["Close"]) - 1) * 100 if float(previous["Close"]) else 0

    tabs = st.tabs([
        "Overview",
        "Chart",
        "Period Consensus",
        "Alpha / Beta",
        "Strategies",
        "Scanner",
    ])

    with tabs[0]:
        cols = st.columns(5)
        with cols[0]:
            metric_card("Last Price", f"₹{price:,.2f}", f"{change:+.2f}% today",
                        p["green"] if change >= 0 else p["red"])
        with cols[1]:
            rsi = safe_float(last["RSI14"])
            rsi_label = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"
            metric_card("RSI 14", f"{rsi:.1f}" if math.isfinite(rsi) else "—", rsi_label)
        with cols[2]:
            metric_card("Buy Signals", str(buys), "of available strategies", p["green"])
        with cols[3]:
            metric_card("Sell Signals", str(sells), "of available strategies", p["red"])
        with cols[4]:
            pill = "pill-buy" if "BUY" in signal else "pill-sell" if "SELL" in signal else "pill-hold"
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Consensus</div>'
                f'<div style="margin-top:12px"><span class="pill {pill}">{signal}</span></div>'
                f'<div class="metric-sub">Net {net:+.1f}%</div></div>',
                unsafe_allow_html=True,
            )

        st.subheader("Key Levels")
        levels = st.columns(4)
        level_values = [
            ("SMA 20", last.get("SMA20")),
            ("SMA 50", last.get("SMA50")),
            ("52W High", last.get("High_52W")),
            ("52W Low", last.get("Low_52W")),
        ]
        for col, (label, value) in zip(levels, level_values):
            with col:
                value = safe_float(value)
                metric_card(label, f"₹{value:,.2f}" if math.isfinite(value) else "—")

        fundamentals = get_fundamentals(ticker)
        if fundamentals:
            st.subheader("Key Fundamentals")
            fund_cols = st.columns(4)
            fund_items = [
                ("Market Cap", fundamentals.get("marketCap")),
                ("Trailing P/E", fundamentals.get("trailingPE")),
                ("Price/Book", fundamentals.get("priceToBook")),
                ("ROE", fundamentals.get("returnOnEquity")),
                ("Current Ratio", fundamentals.get("currentRatio")),
                ("Debt/Equity", fundamentals.get("debtToEquity")),
                ("Operating Margin", fundamentals.get("operatingMargins")),
                ("Beta", fundamentals.get("beta")),
            ]
            for i, (label, value) in enumerate(fund_items):
                with fund_cols[i % 4]:
                    value = safe_float(value)
                    if "Margin" in label or "ROE" == label:
                        if math.isfinite(value):
                            display = f"{value * 100:.1f}%"
                        else:
                            display = "—"
                    elif "Market Cap" == label:
                        display = f"₹{value / 1e7:,.0f} Cr" if math.isfinite(value) else "—"
                    else:
                        display = f"{value:.2f}" if math.isfinite(value) else "—"
                    metric_card(label, display)

    with tabs[1]:
        chart_choice = st.segmented_control(
            "Chart view",
            ["Candles", "Indicators"],
            default="Candles",
        )
        fig = make_candle_chart(df, ticker) if chart_choice == "Candles" else make_indicator_chart(df)
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.subheader("Period Consensus")
        overall, period_cards = render_period_consensus(df, get_fundamentals(ticker))
        cols = st.columns(len(period_cards))
        for col, (label, score, period_signal, buy_count, sell_count) in zip(cols, period_cards):
            with col:
                pill = "pill-buy" if "BUY" in period_signal else "pill-sell" if "SELL" in period_signal else "pill-hold"
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{score:.1f}/10</div>'
                    f'<div style="margin-top:7px"><span class="pill {pill}">{period_signal}</span></div>'
                    f'<div class="metric-sub">{buy_count} buy · {sell_count} sell</div></div>',
                    unsafe_allow_html=True,
                )
        st.caption(f"Weighted composite score: **{overall:.1f}/10**")

    with tabs[3]:
        st.subheader("Alpha / Beta vs Nifty 50")
        ab = compute_alpha_beta(ticker)
        if ab is None:
            st.info("At least 120 overlapping trading observations are required.")
        else:
            ab_cols = st.columns(5)
            ab_items = [
                ("Alpha", f"{ab['alpha']:+.2f}%", "Annualized excess"),
                ("Beta", f"{ab['beta']:.2f}", "Market sensitivity"),
                ("Sharpe", f"{ab['sharpe']:.2f}", "Risk-adjusted"),
                ("R²", f"{ab['r2']:.2f}", "Benchmark fit"),
                ("Max Drawdown", f"{ab['max_drawdown']:.1f}%", "Observed period"),
            ]
            for col, (label, value, sub) in zip(ab_cols, ab_items):
                with col:
                    metric_card(label, value, sub)

            stock = download_history(ticker, "2y", "1d")
            bench = download_history("^NSEI", "2y", "1d")
            if stock is not None and bench is not None:
                sr = stock["Close"].pct_change().dropna()
                br = bench["Close"].pct_change().dropna()
                common = sr.index.intersection(br.index)
                if len(common) > 1:
                    stock_cum = (1 + sr.loc[common]).cumprod() * 100
                    bench_cum = (1 + br.loc[common]).cumprod() * 100
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=common, y=stock_cum, name=ticker,
                                             line={"width": 2}))
                    fig.add_trace(go.Scatter(x=common, y=bench_cum, name="Nifty 50",
                                             line={"width": 2, "dash": "dot"}))
                    st.plotly_chart(chart_layout(fig, "Normalized Performance", 420),
                                    use_container_width=True)

    with tabs[4]:
        st.subheader("Strategy Signals")
        if strategies.empty:
            st.info("Not enough data for strategies.")
        else:
            display = strategies.copy()
            display["Signal"] = display["Signal"].map({
                "BUY": "🟢 BUY",
                "SELL": "🔴 SELL",
                "HOLD": "⚪ HOLD",
            })
            st.dataframe(display, use_container_width=True, hide_index=True, height=560)

    with tabs[5]:
        render_scanner()


if __name__ == "__main__":
    main()
