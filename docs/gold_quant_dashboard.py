#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 30 18:06:16 2026

@author: drashtigehlot
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import threading
import time
from random import randint

from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract

st.set_page_config(
    page_title="SPX vs High-Beta Correlation Analyzer (IBKR)",
    layout="wide"
)

st.title("SPX vs. High-Beta Stocks: Correlation & Downside Hedge Analyzer (IBKR)")
st.markdown(
    "Analyze overall correlation, rolling correlation, **downside-day beta/correlation**, "
    "and hedge reliability between **SPX** and high-beta single stocks using historical data from **TWS / IB Gateway**."
)


# --- IBKR API Wrapper ---
class IBHistApp(EWrapper, EClient):
    def __init__(self):
        EClient.__init__(self, self)
        self.data = {}
        self.errors = []
        self.done_events = {}

    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        # Ignore informational farm connection messages
        if errorCode in (2104, 2106, 2107, 2158, 2119, 2103, 2105):
            return
        self.errors.append(f"Req {reqId} | Code {errorCode}: {errorString}")
        if reqId in self.done_events:
            self.done_events[reqId].set()

    def historicalData(self, reqId, bar):
        if reqId not in self.data:
            self.data[reqId] = []
        self.data[reqId].append({
            "Date": bar.date,
            "Close": bar.close
        })

    def historicalDataEnd(self, reqId, start, end):
        if reqId in self.done_events:
            self.done_events[reqId].set()


def make_spx_contract() -> Contract:
    c = Contract()
    c.symbol = "SPX"
    c.secType = "IND"
    c.exchange = "CBOE"
    c.currency = "USD"
    return c


def make_stock_contract(symbol: str) -> Contract:
    c = Contract()
    c.symbol = symbol
    c.secType = "STK"
    c.exchange = "SMART"
    c.currency = "USD"
    return c


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ibkr_history(host: str, port: int, stock_tickers: list[str], duration_str: str):
    """
    Connects to TWS / IB Gateway with a random clientId, fetches daily ADJUSTED_LAST
    bars for SPX and each stock sequentially, and returns a merged closing-price DataFrame.
    """
    app = IBHistApp()
    client_id = randint(1000, 99999)
    app.connect(host, port, clientId=client_id)

    api_thread = threading.Thread(target=app.run, daemon=True)
    api_thread.start()

    # Wait briefly for socket handshake
    time.sleep(1.0)
    if not app.isConnected():
        raise ConnectionError(
            f"Could not connect to IBKR at {host}:{port} (clientId={client_id}). "
            "Ensure TWS or IB Gateway is running and API connections are enabled."
        )

    all_series = {}
    errors = []

    requests = [("SPX", make_spx_contract())] + [(t, make_stock_contract(t)) for t in stock_tickers]

    try:
        for idx, (label, contract) in enumerate(requests, start=1):
            done_evt = threading.Event()
            app.done_events[idx] = done_evt
            app.data[idx] = []

            app.reqHistoricalData(
                reqId=idx,
                contract=contract,
                endDateTime="",
                durationStr=duration_str,
                barSizeSetting="1 day",
                whatToShow="ADJUSTED_LAST",
                useRTH=1,
                formatDate=1,
                keepUpToDate=False,
                chartOptions=[]
            )

            # Extended timeout for longer multi-decade pulls (e.g., 20 Y)
            finished = done_evt.wait(timeout=45)
            if not finished:
                errors.append(f"Timeout waiting for {label} historical data ({duration_str}).")
                continue

            if app.data[idx]:
                df_tmp = pd.DataFrame(app.data[idx])
                df_tmp["Date"] = pd.to_datetime(df_tmp["Date"])
                df_tmp.set_index("Date", inplace=True)
                all_series[label] = df_tmp["Close"]
            else:
                errors.append(f"No data returned for {label}.")
    finally:
        app.disconnect()
        time.sleep(0.2)

    if app.errors:
        errors.extend(app.errors)

    if not all_series:
        return pd.DataFrame(), errors

    prices_df = pd.DataFrame(all_series).sort_index()
    return prices_df, errors


# --- Sidebar Controls ---
st.sidebar.header("IBKR Connection")
ib_host = st.sidebar.text_input("Host", value="127.0.0.1")
ib_port = st.sidebar.number_input("Port (7496 Live / 7497 Paper / 4001-4002 GW)", value=7497, step=1)

st.sidebar.header("Analysis Parameters")
default_tickers = "NVDA, TSLA, META, AMD, COIN, MSTR"
ticker_input = st.sidebar.text_input(
    "High-Beta Stock Tickers (comma-separated)",
    value=default_tickers
)
stock_tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

lookback_options = {
    "6 Months": "6 M",
    "1 Year": "1 Y",
    "2 Years": "2 Y",
    "3 Years": "3 Y",
    "5 Years": "5 Y",
    "10 Years": "10 Y",
    "15 Years": "15 Y",
    "20 Years": "20 Y",
}
lookback_label = st.sidebar.selectbox("Lookback Period", list(lookback_options.keys()), index=7)
duration_str = lookback_options[lookback_label]

rolling_window = st.sidebar.slider("Rolling Window (Trading Days)", min_value=10, max_value=252, value=30, step=5)
down_threshold_pct = st.sidebar.slider(
    "SPX 'Stress Day' Threshold (%)",
    min_value=-3.0,
    max_value=-0.25,
    value=-1.0,
    step=0.25,
    help="Days where SPX closes at or below this daily return %."
)

if st.sidebar.button("Clear Cache & Refetch Data"):
    st.cache_data.clear()

# --- Fetch Data ---
with st.spinner(f"Connecting to IBKR and pulling {duration_str} of daily ADJUSTED_LAST bars..."):
    try:
        prices, ib_errors = fetch_ibkr_history(ib_host, int(ib_port), stock_tickers, duration_str)
    except Exception as e:
        st.error(str(e))
        st.stop()

if ib_errors:
    with st.expander("IBKR API Notices / Warnings", expanded=False):
        for err in ib_errors:
            st.warning(err)

if prices.empty or "SPX" not in prices.columns:
    st.error("Failed to fetch SPX data from IBKR. Verify market data permissions and TWS/Gateway status.")
    st.stop()

valid_stocks = [t for t in stock_tickers if t in prices.columns and prices[t].dropna().shape[0] > rolling_window]
if not valid_stocks:
    st.error("No valid stock tickers with sufficient history found.")
    st.stop()

# Keep common overlapping dates across all selected tickers (note: newer IPOs like COIN will truncate the window)
prices = prices[["SPX"] + valid_stocks].dropna()
returns = prices.pct_change().dropna()

if returns.empty:
    st.error("No overlapping trading days found across the selected tickers.")
    st.stop()

# --- Summary Metrics Table ---
st.subheader("1. Overall vs. Downside Stress-Day Statistics")

down_mask = returns["SPX"] <= (down_threshold_pct / 100.0)
down_days = returns[down_mask]
spx_var = returns["SPX"].var()

summary_rows = []
for stk in valid_stocks:
    overall_corr = returns["SPX"].corr(returns[stk])
    overall_beta = returns["SPX"].cov(returns[stk]) / spx_var if spx_var != 0 else np.nan

    if len(down_days) >= 5:
        down_corr = down_days["SPX"].corr(down_days[stk])
        down_capture = down_days[stk].mean() / down_days["SPX"].mean() if down_days["SPX"].mean() != 0 else np.nan
        hedge_fail_rate = (down_days[stk] > 0).mean() * 100
        up_flat_mask = returns["SPX"] >= 0
        idiosyncratic_drop_rate = (returns.loc[up_flat_mask, stk] <= -0.02).mean() * 100
    else:
        down_corr = np.nan
        down_capture = np.nan
        hedge_fail_rate = np.nan
        idiosyncratic_drop_rate = np.nan

    summary_rows.append({
        "Ticker": stk,
        "Overall Corr": round(overall_corr, 3),
        "Overall Beta": round(overall_beta, 2),
        f"Stress-Day Corr (SPX <= {down_threshold_pct}%)": round(down_corr, 3) if not np.isnan(down_corr) else None,
        "Avg Down-Day Beta (Capture)": round(down_capture, 2) if not np.isnan(down_capture) else None,
        "Stress Days Stock Closed UP (%)": round(hedge_fail_rate, 1) if not np.isnan(hedge_fail_rate) else None,
        "SPX Flat/Up Days Stock <= -2% (%)": round(idiosyncratic_drop_rate, 1) if not np.isnan(idiosyncratic_drop_rate) else None,
    })

summary_df = pd.DataFrame(summary_rows).set_index("Ticker")
date_range_str = f"{returns.index.min().strftime('%Y-%m-%d')} to {returns.index.max().strftime('%Y-%m-%d')}"
st.caption(
    f"Overlapping range: **{date_range_str}** | Trading days analyzed: **{len(returns)}** | "
    f"SPX stress days (≤ {down_threshold_pct}%): **{len(down_days)}**"
)
st.dataframe(summary_df, use_container_width=True)

# --- Correlation Matrix Heatmap & Rolling Correlation ---
col1, col2 = st.columns([1, 1.4])

with col1:
    st.subheader("2. Full-Period Correlation Matrix")
    corr_matrix = returns.corr()
    fig_heat = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto"
    )
    fig_heat.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=420)
    st.plotly_chart(fig_heat, use_container_width=True)

with col2:
    st.subheader(f"3. {rolling_window}-Day Rolling Correlation with SPX")
    rolling_corrs = pd.DataFrame(index=returns.index)
    for stk in valid_stocks:
        rolling_corrs[stk] = returns["SPX"].rolling(rolling_window).corr(returns[stk])
    rolling_corrs = rolling_corrs.dropna()

    fig_roll = go.Figure()
    for stk in valid_stocks:
        fig_roll.add_trace(go.Scatter(
            x=rolling_corrs.index,
            y=rolling_corrs[stk],
            mode="lines",
            name=stk,
            line=dict(width=1.8)
        ))
    fig_roll.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_roll.update_layout(
        yaxis=dict(title="Correlation", range=[-0.5, 1.05]),
        xaxis=dict(title="Date"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=30, b=20),
        height=420
    )
    st.plotly_chart(fig_roll, use_container_width=True)

# --- Scatter Plot for Selected Stock ---
st.subheader("4. Daily Return Scatter & Hedge Fit (SPX vs. Single Stock)")
selected_stock = st.selectbox("Select Stock to Inspect", valid_stocks, index=0)

scatter_df = pd.DataFrame({
    "SPX (%)": returns["SPX"] * 100,
    f"{selected_stock} (%)": returns[selected_stock] * 100,
    "Regime": np.where(down_mask, f"SPX Stress Day (≤ {down_threshold_pct}%)", "Normal / Up Day")
}, index=returns.index)

fig_scat = px.scatter(
    scatter_df,
    x="SPX (%)",
    y=f"{selected_stock} (%)",
    color="Regime",
    color_discrete_map={
        f"SPX Stress Day (≤ {down_threshold_pct}%)": "#EF553B",
        "Normal / Up Day": "#636EFA"
    },
    hover_data=[scatter_df.index.strftime("%Y-%m-%d")],
    opacity=0.7
)

x_vals = scatter_df["SPX (%)"].values
y_vals = scatter_df[f"{selected_stock} (%)"].values
slope, intercept = np.polyfit(x_vals, y_vals, 1)
x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
fig_scat.add_trace(go.Scatter(
    x=x_line,
    y=slope * x_line + intercept,
    mode="lines",
    name=f"OLS Beta = {slope:.2f}",
    line=dict(color="black", width=2, dash="dash")
))
fig_scat.add_hline(y=0, line_color="lightgray", line_width=1)
fig_scat.add_vline(x=0, line_color="lightgray", line_width=1)
fig_scat.update_layout(height=450, margin=dict(l=20, r=20, t=30, b=20))
st.plotly_chart(fig_scat, use_container_width=True)

# --- Normalized Cumulative Performance ---
st.subheader("5. Normalized Cumulative Price Performance (Base = 100)")
norm_prices = (prices / prices.iloc[0]) * 100

fig_perf = go.Figure()
for col in norm_prices.columns:
    width = 2.8 if col == "SPX" else 1.5
    dash = "solid" if col == "SPX" else "dot"
    fig_perf.add_trace(go.Scatter(
        x=norm_prices.index,
        y=norm_prices[col],
        mode="lines",
        name=col,
        line=dict(width=width, dash=dash)
    ))
fig_perf.update_layout(
    yaxis=dict(title="Indexed Value (Start = 100)"),
    xaxis=dict(title="Date"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=400,
    margin=dict(l=20, r=20, t=30, b=20)
)
st.plotly_chart(fig_perf, use_container_width=True)