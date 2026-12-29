#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 25 15:21:46 2026

@author: drashtigehlot
"""

import traceback
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import gex_0dte_engine as eng

st.set_page_config(page_title="0DTE SPX/ES Regime & GEX", layout="wide")
st.title("0DTE SPX/ES Heuristic GEX, Flow & Regime Monitor")
st.caption("Heuristic GEX only (not an audited dealer book). Validate fills and risk limits independently.")


def safe_compute_gex(chain_df, spot, dealer_sign, call_sign, put_sign):
    df = chain_df.copy()
    df["right"] = df["right"].astype(str).str.upper().str.strip().str[0]
    for col in ("strike", "oi", "gamma"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["strike", "oi", "gamma"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    else:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

    # Ensure both C and P exist so pivot_table columns are deterministic
    if not {"C", "P"}.issubset(set(df["right"].unique())):
        base_strike = float(df["strike"].iloc[0]) if len(df) else spot
        pad = pd.DataFrame([
            {"strike": base_strike, "right": "C", "oi": 0.0, "gamma": 0.0, "volume": 0.0},
            {"strike": base_strike, "right": "P", "oi": 0.0, "gamma": 0.0, "volume": 0.0},
        ])
        df = pd.concat([df, pad], ignore_index=True)

    return eng.compute_0dte_gex(
        df,
        spot=float(spot),
        multiplier=100.0,
        dealer_sign=float(dealer_sign),
        call_sign=float(call_sign),
        put_sign=float(put_sign),
    )


with st.sidebar:
    st.header("Feed, Basis & Gates")
    source_mode = st.radio("ES Source", ["Mock / Offline", "IBKR TWS/Gateway"])
    expiry_ym = st.text_input("ES Contract (YYYYMM)", value="202703")
    ib_host = st.text_input("IBKR Host", value="127.0.0.1")
    ib_port = st.number_input("IBKR Port", value=7497, step=1)
    spx_basis = st.number_input("ES-to-SPX Basis (pts)", value=0.0, step=0.5)
    iv_input = st.slider("0DTE ATM IV (annualized)", min_value=0.05, max_value=0.60, value=0.16, step=0.01)
    dealer_sign = st.selectbox("Dealer Sign", [-1.0, 1.0], index=0)
    call_sign = st.selectbox("Call Heuristic Sign", [-1.0, 1.0], index=0)
    put_sign = st.selectbox("Put Heuristic Sign", [1.0, -1.0], index=0)
    snapshot_age_s = st.number_input("Chain Snapshot Age (s)", value=45.0, min_value=0.0, step=15.0)
    max_age_s = st.number_input("Max Snapshot Age (s)", value=300.0, min_value=30.0, step=30.0)
    mins_to_close = st.number_input("Minutes to Close", value=180.0, min_value=0.0, step=15.0)
    chain_csv = st.file_uploader("0DTE Chain CSV (strike,right,oi,gamma[,volume])", type=["csv"])

try:
    if source_mode == "IBKR TWS/Gateway":
        es_df = eng.fetch_es_intraday_ibkr(expiry_yyyymm=expiry_ym, host=ib_host, port=int(ib_port))
        if es_df is None or es_df.empty:
            st.warning("No IBKR ES bars returned; using mock intraday series.")
            es_df, mock_chain = eng.make_mock_0dte_data(spot=6050.0)
        else:
            _, mock_chain = eng.make_mock_0dte_data(spot=float(es_df["close"].iloc[-1]) + float(spx_basis))
    else:
        es_df, mock_chain = eng.make_mock_0dte_data(spot=6050.0)

    if chain_csv is not None:
        chain_df = pd.read_csv(chain_csv)
    else:
        chain_df = mock_chain

    spx_spot = float(es_df["close"].iloc[-1]) + float(spx_basis)
    gex_curve = safe_compute_gex(chain_df, spx_spot, dealer_sign, call_sign, put_sign)

    state = eng.classify_0dte_regime(
        gex_curve=gex_curve,
        es_df=es_df,
        iv_annualized=float(iv_input),
        spx_basis=float(spx_basis),
        snapshot_age_s=float(snapshot_age_s),
        max_snapshot_age_s=float(max_age_s),
        minutes_to_close=float(mins_to_close),
    )

    if state.entry_allowed:
        st.success(f"**ENTRY ALLOWED — {state.regime}** | {state.bias_note}")
    else:
        reasons = "; ".join(state.veto_reasons) if state.veto_reasons else "Stock vs. Flow divergence"
        st.error(f"**ENTRY VETOED — {state.regime}** | Reasons: {reasons}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("SPX Spot (Est.)", f"{state.spot:,.2f}")
    c2.metric("VWAP (Est.)", f"{state.vwap:,.2f}", delta=f"{state.spot - state.vwap:+.2f}")
    c3.metric("Gamma Flip", f"{state.gamma_flip:,.1f}" if state.gamma_flip is not None else "N/A")
    pw_txt = f"{state.put_wall:.0f}" if state.put_wall is not None else "N/A"
    cw_txt = f"{state.call_wall:.0f}" if state.call_wall is not None else "N/A"
    c4.metric("Put / Call Wall", f"{pw_txt} / {cw_txt}")
    c5.metric("IV vs RV", f"{iv_input*100:.1f}% / {state.rv_annualized*100:.1f}%")
    c6.metric("OI vs Flow Align", "ALIGNED" if state.aligned else "DIVERGENT")

    idea = state.spx_trade_idea or {}
    st.markdown(
        f"**Suggested SPX Structure:** {idea.get('structure', 'N/A')}  |  "
        f"**Legs:** `{idea.get('legs', 'N/A')}`  |  "
        f"**Invalidation:** {idea.get('invalidation', 'N/A')}"
    )

    col_l, col_m, col_r = st.columns(3)

    with col_l:
        fig_px = go.Figure()
        fig_px.add_trace(go.Scatter(x=es_df["time"], y=es_df["close"] + spx_basis, name="SPX Est."))
        fig_px.add_trace(go.Scatter(x=es_df["time"], y=es_df["vwap"] + spx_basis, name="VWAP", line=dict(dash="dash")))
        if state.gamma_flip is not None:
            fig_px.add_hline(y=state.gamma_flip, line_dash="dot", annotation_text="Flip")
        fig_px.update_layout(title="Price vs. VWAP & Flip", height=380)
        st.plotly_chart(fig_px, use_container_width=True)

    with col_m:
        colors = np.where(gex_curve["net_gex"].to_numpy() >= 0, "#16a34a", "#dc2626")
        fig_gex = go.Figure()
        fig_gex.add_trace(go.Bar(x=gex_curve["strike"], y=gex_curve["net_gex"] / 1e6, marker_color=colors, name="Heuristic Net GEX ($M)"))
        fig_gex.add_vline(x=spx_spot, line_dash="dash", annotation_text="Spot")
        fig_gex.update_layout(title="Heuristic Net GEX ($M)", height=380)
        st.plotly_chart(fig_gex, use_container_width=True)

    with col_r:
        fig_raw = go.Figure()
        fig_raw.add_trace(go.Bar(x=gex_curve["strike"], y=gex_curve["unsigned_gex"] / 1e6, name="Unsigned OI GEX ($M)"))
        fig_raw.add_trace(go.Bar(x=gex_curve["strike"], y=gex_curve["flow_gex"] / 1e6, name="Flow Proxy GEX ($M)"))
        fig_raw.update_layout(title="Unsigned OI vs. Flow Proxy ($M)", barmode="group", height=380)
        st.plotly_chart(fig_raw, use_container_width=True)

    st.dataframe(gex_curve, use_container_width=True)

except Exception:
    st.error("Dashboard runtime error — traceback below:")
    st.code(traceback.format_exc())