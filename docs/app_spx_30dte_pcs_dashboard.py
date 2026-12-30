#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 17:57:05 2026

@author: drashtigehlot
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from ibapi.client import EClient
    from ibapi.contract import Contract
    from ibapi.wrapper import EWrapper
    HAS_IBAPI = True
except ImportError:
    HAS_IBAPI = False


# ============================================================
# Black-Scholes, Calibrated Smile & SPX-IV Term-Structure Helpers
# ============================================================
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_put_price_and_delta(
    spot: float,
    strike: float,
    t_years: float,
    vol: float,
    rate: float = 0.0433,
    div_yield: float = 0.013,
) -> Tuple[float, float]:
    if t_years <= 0.0 or vol <= 0.0:
        intrinsic = max(strike - spot, 0.0)
        delta = -1.0 if spot < strike else 0.0
        return float(intrinsic), float(delta)
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * vol * vol) * t_years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_q = math.exp(-div_yield * t_years)
    disc_r = math.exp(-rate * t_years)
    price = strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1)
    delta = -disc_q * norm_cdf(-d1)
    return float(price), float(delta)


def skew_to_smile_params(skew_val: float, t_years: float = 45.0 / 252.0) -> Tuple[float, float]:
    s = float(np.clip(skew_val, 100.0, 180.0))
    tenor_damp = 1.0 / max(0.75, math.sqrt(max(t_years, 1e-4) / (30.0 / 252.0)))
    slope = np.clip((s - 100.0) * 0.00022 * tenor_damp, 0.002, 0.018)
    curvature = np.clip((s - 100.0) * 0.00005 * tenor_damp, 0.0005, 0.005)
    return float(slope), float(curvature)


def smile_vol(
    spot: float,
    strike: float,
    atm_iv: float,
    skew_slope: float,
    curvature: float,
) -> float:
    moneyness = math.log(max(strike, 1e-6) / max(spot, 1e-6))
    otm_units = max(0.0, -moneyness / 0.10)
    vol = atm_iv + skew_slope * otm_units + curvature * (otm_units ** 2)
    return float(np.clip(vol, 0.05, 0.85))


def scaled_atm_iv_for_dte(
    atm_iv_30: float,
    vix_pct: float,
    vix3m_pct: float,
    target_dte: float,
    ts_damping: float = 0.35,
) -> float:
    base_iv = max(float(atm_iv_30), 0.05)
    v30 = max(float(vix_pct), 1.0)
    v90 = max(float(vix3m_pct), 1.0)
    raw_ratio = float(np.clip(v90 / v30, 0.70, 1.50))
    damped_ratio = float(np.clip(1.0 + float(ts_damping) * (raw_ratio - 1.0), 0.80, 1.20))

    d = float(target_dte)
    if d <= 30.0:
        return base_iv
    if d >= 90.0:
        return float(np.clip(base_iv * damped_ratio, 0.05, 1.50))

    w = (d - 30.0) / (90.0 - 30.0)
    return float(np.clip(base_iv * ((1.0 - w) + w * damped_ratio), 0.05, 1.50))


def solve_put_strike_for_delta(
    spot: float,
    target_delta: float,
    t_years: float,
    atm_iv: float,
    skew_slope: float,
    curvature: float,
    rate: float = 0.0433,
    div_yield: float = 0.013,
    tick_size: float = 5.0,
) -> Tuple[float, float, float]:
    low, high = spot * 0.65, spot * 0.995
    for _ in range(80):
        mid = 0.5 * (low + high)
        iv_mid = smile_vol(spot, mid, atm_iv, skew_slope, curvature)
        _, d_mid = bs_put_price_and_delta(spot, mid, t_years, iv_mid, rate, div_yield)
        if d_mid < target_delta:
            high = mid
        else:
            low = mid

    strike = round((0.5 * (low + high)) / tick_size) * tick_size
    strike = min(strike, spot - tick_size)
    iv_k = smile_vol(spot, strike, atm_iv, skew_slope, curvature)
    price_k, _ = bs_put_price_and_delta(spot, strike, t_years, iv_k, rate, div_yield)
    return float(strike), float(iv_k), float(price_k)


def normalize_irx_to_decimal(val: float) -> float:
    if not np.isfinite(val) or val <= 0:
        return 0.0433
    v = float(val)
    if v > 15.0:
        v = v / 1000.0
    if v > 0.25:
        v = v / 100.0
    if not (0.0 <= v <= 0.15):
        return 0.0433
    return v


# ============================================================
# IBKR Historical Data Client (ADJUSTED_LAST + randint clientId)
# ============================================================
if HAS_IBAPI:
    class IBKRHistoricalClient(EWrapper, EClient):
        def __init__(self):
            EWrapper.__init__(self)
            EClient.__init__(self, self)
            self.bars: Dict[int, List[dict]] = {}
            self.events: Dict[int, threading.Event] = {}
            self.errors: Dict[int, List[Tuple[int, str]]] = {}

        def historicalData(self, reqId, bar):
            self.bars.setdefault(reqId, []).append({
                "date": str(bar.date)[:8],
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
            })

        def historicalDataEnd(self, reqId, start, end):
            if reqId in self.events:
                self.events[reqId].set()

        def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
            if errorCode not in (2104, 2106, 2158):
                self.errors.setdefault(reqId, []).append((errorCode, errorString))
                if reqId in self.events and errorCode in (162, 200, 321, 354, 420):
                    self.events[reqId].set()

    def make_contract(symbol: str, sec_type: str = "IND", exchange: str = "CBOE") -> Contract:
        c = Contract()
        c.symbol = symbol
        c.secType = sec_type
        c.exchange = exchange
        c.currency = "USD"
        return c

    def _request_one_bar_set(
        app: IBKRHistoricalClient,
        contract: Contract,
        end_dt: str,
        duration_str: str,
        what_to_show: str,
        timeout_sec: float = 25.0,
    ) -> pd.DataFrame:
        req_id = random.randint(10000, 999999)
        ev = threading.Event()
        app.events[req_id] = ev
        app.bars[req_id] = []

        app.reqHistoricalData(
            reqId=req_id,
            contract=contract,
            endDateTime=end_dt,
            durationStr=duration_str,
            barSizeSetting="1 day",
            whatToShow=what_to_show,
            useRTH=1,
            formatDate=1,
            keepUpToDate=False,
            chartOptions=[],
        )
        ev.wait(timeout=timeout_sec)

        rows = app.bars.get(req_id, [])
        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close"])

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")
        return df[df["date"].dt.dayofweek < 5].reset_index(drop=True)

    def fetch_ibkr_6y_series(
        app: IBKRHistoricalClient,
        symbol: str,
        what_to_show: str,
        sec_type: str = "IND",
        exchange: str = "CBOE",
        lookback_years: int = 6,
        pause_sec: float = 1.2,
    ) -> pd.DataFrame:
        contract = make_contract(symbol, sec_type=sec_type, exchange=exchange)
        frames: List[pd.DataFrame] = []

        initial = _request_one_bar_set(app, contract, "", f"{lookback_years} Y", what_to_show)
        if not initial.empty:
            frames.append(initial)
            earliest = initial["date"].min()
            end_dt = (earliest - pd.Timedelta(days=1)).strftime("%Y%m%d-23:59:59")
            target_start = initial["date"].max() - pd.DateOffset(years=lookback_years)
        else:
            end_dt = ""
            target_start = pd.Timestamp.today().normalize() - pd.DateOffset(years=lookback_years)

        for _ in range(lookback_years):
            if frames and frames[-1]["date"].min() <= target_start:
                break
            chunk = _request_one_bar_set(app, contract, end_dt, "1 Y", what_to_show)
            if chunk.empty:
                break
            frames.append(chunk)
            next_end = (chunk["date"].min() - pd.Timedelta(days=1)).strftime("%Y%m%d-23:59:59")
            if next_end == end_dt:
                break
            end_dt = next_end
            time.sleep(pause_sec)

        if not frames:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close"])

        out = pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date")
        out = out[out["date"].dt.dayofweek < 5].reset_index(drop=True)
        cutoff = out["date"].max() - pd.DateOffset(years=lookback_years)
        return out[out["date"] >= cutoff].reset_index(drop=True)


# ============================================================
# Backtest Engine (45-DTE & 90-DTE — 4 Hold Periods)
# ============================================================
@dataclass
class PCSTenorConfig:
    dte_label: str
    lookback_years: int = 6
    entry_dte_calendar: int = 45
    path_trading_days: int = 32
    two_wk_td: int = 10
    four_wk_td: int = 20
    short_delta: float = -0.20
    fixed_width_pts: float = 100.0
    rate: float = 0.0433
    div_yield: float = 0.013
    tick_size: float = 5.0
    slippage_pts: float = 0.25
    commission_usd: float = 3.50
    num_contracts: int = 1
    ts_damping: float = 0.35
    credit_haircut: float = 1.00


def config_for_tenor(
    tenor: str,
    lookback_years: int,
    fixed_width_pts: float,
    slippage_pts: float,
    commission_usd: float,
    num_contracts: int,
    ts_damping: float,
    credit_haircut: float,
) -> PCSTenorConfig:
    if tenor == "90 DTE":
        return PCSTenorConfig(
            dte_label="90 DTE",
            lookback_years=lookback_years,
            entry_dte_calendar=90,
            path_trading_days=63,
            fixed_width_pts=fixed_width_pts,
            slippage_pts=slippage_pts,
            commission_usd=commission_usd,
            num_contracts=num_contracts,
            ts_damping=ts_damping,
            credit_haircut=credit_haircut,
        )
    return PCSTenorConfig(
        dte_label="45 DTE",
        lookback_years=lookback_years,
        entry_dte_calendar=45,
        path_trading_days=32,
        fixed_width_pts=fixed_width_pts,
        slippage_pts=slippage_pts,
        commission_usd=commission_usd,
        num_contracts=num_contracts,
        ts_damping=ts_damping,
        credit_haircut=credit_haircut,
    )


def build_longitudinal_panel(
    spx_ohlc: pd.DataFrame,
    spx_iv: pd.DataFrame,
    skew_df: pd.DataFrame,
    irx_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    vix3m_df: pd.DataFrame,
    hyg_df: pd.DataFrame,
    cfg: PCSTenorConfig,
) -> pd.DataFrame:
    iv_col = spx_iv[["date", "close"]].rename(columns={"close": "atm_iv"}).copy()
    if iv_col["atm_iv"].median() > 1.5:
        iv_col["atm_iv"] = iv_col["atm_iv"] / 100.0

    panel = pd.merge(spx_ohlc, iv_col, on="date", how="inner")
    panel = panel[panel["date"].dt.dayofweek < 5].sort_values("date").reset_index(drop=True)

    cutoff = panel["date"].max() - pd.DateOffset(years=cfg.lookback_years)
    panel = panel[panel["date"] >= cutoff].reset_index(drop=True)

    if not skew_df.empty:
        sk_col = skew_df[["date", "close"]].rename(columns={"close": "skew"}).sort_values("date")
        m_sk = pd.merge_asof(panel[["date"]], sk_col, on="date", direction="backward")
        panel["skew"] = m_sk["skew"].ffill().fillna(125.0)
    else:
        panel["skew"] = 125.0

    if not irx_df.empty:
        r_col = irx_df[["date", "close"]].rename(columns={"close": "rf_rate"}).sort_values("date")
        r_col["rf_rate"] = r_col["rf_rate"].apply(normalize_irx_to_decimal)
        m_r = pd.merge_asof(panel[["date"]], r_col, on="date", direction="backward")
        panel["rf_rate"] = m_r["rf_rate"].ffill().fillna(cfg.rate)
    else:
        panel["rf_rate"] = cfg.rate

    if not vix_df.empty:
        v_col = vix_df[["date", "close"]].rename(columns={"close": "vix_close"}).sort_values("date")
        m_v = pd.merge_asof(panel[["date"]], v_col, on="date", direction="backward")
        panel["vix_close"] = m_v["vix_close"].ffill().fillna(panel["atm_iv"] * 100.0)
    else:
        panel["vix_close"] = panel["atm_iv"] * 100.0

    if not vix3m_df.empty:
        v3_col = vix3m_df[["date", "close"]].rename(columns={"close": "vix3m_close"}).sort_values("date")
        m_v3 = pd.merge_asof(panel[["date"]], v3_col, on="date", direction="backward")
        panel["vix3m_close"] = m_v3["vix3m_close"].ffill().fillna(panel["vix_close"])
    else:
        panel["vix3m_close"] = panel["vix_close"]

    panel["iv_tenor"] = [
        scaled_atm_iv_for_dte(a_iv, v30, v90, float(cfg.entry_dte_calendar), cfg.ts_damping)
        for a_iv, v30, v90 in zip(
            panel["atm_iv"].to_numpy(dtype=float),
            panel["vix_close"].to_numpy(dtype=float),
            panel["vix3m_close"].to_numpy(dtype=float),
        )
    ]

    if not hyg_df.empty:
        h_col = hyg_df[["date", "close"]].rename(columns={"close": "hyg_close"}).sort_values("date")
        m_h = pd.merge_asof(panel[["date"]], h_col, on="date", direction="backward")
        panel["hyg_close"] = m_h["hyg_close"]
    else:
        panel["hyg_close"] = np.nan

    hyg_peak_22d = panel["hyg_close"].rolling(22, min_periods=1).max()
    panel["hyg_dd_22d"] = (panel["hyg_close"] / hyg_peak_22d) - 1.0

    n = len(panel)
    half_step = max(1, cfg.path_trading_days // 2)
    two_wk_step = max(1, cfg.path_trading_days - cfg.two_wk_td)
    four_wk_step = max(1, cfg.path_trading_days - cfg.four_wk_td)
    mult = float(max(1, cfg.num_contracts))
    total_comm = cfg.commission_usd * mult

    spots = panel["close"].to_numpy(dtype=float)
    atm_iv_arr = panel["atm_iv"].to_numpy(dtype=float)
    ivs = panel["iv_tenor"].to_numpy(dtype=float)
    vix_arr = panel["vix_close"].to_numpy(dtype=float)
    vix3m_arr = panel["vix3m_close"].to_numpy(dtype=float)
    skews = panel["skew"].to_numpy(dtype=float)
    rates = panel["rf_rate"].to_numpy(dtype=float)

    k_short = np.full(n, np.nan)
    k_long = np.full(n, np.nan)
    width = np.full(n, np.nan)
    credit_d0 = np.full(n, np.nan)
    pnl_end = np.full(n, np.nan)
    pnl_half = np.full(n, np.nan)
    pnl_2wk = np.full(n, np.nan)
    pnl_4wk = np.full(n, np.nan)
    path_cols = {f"pcs_val_d{k:02d}": np.full(n, np.nan) for k in range(1, cfg.path_trading_days + 1)}

    t_entry = cfg.entry_dte_calendar / 252.0

    for i in range(n):
        s0, iv0, r0 = spots[i], ivs[i], rates[i]
        if not (np.isfinite(s0) and np.isfinite(iv0) and s0 > 0 and iv0 > 0):
            continue

        slope0, curv0 = skew_to_smile_params(skews[i], t_entry)
        ks, _, ps0 = solve_put_strike_for_delta(
            s0, cfg.short_delta, t_entry, iv0, slope0, curv0, r0, cfg.div_yield, cfg.tick_size
        )
        kl = ks - cfg.fixed_width_pts
        iv_l0 = smile_vol(s0, kl, iv0, slope0, curv0)
        pl0, _ = bs_put_price_and_delta(s0, kl, t_entry, iv_l0, r0, cfg.div_yield)

        raw_c0 = max(0.0, ps0 - pl0) * cfg.credit_haircut
        c0 = max(0.0, raw_c0 - cfg.slippage_pts)
        k_short[i], k_long[i], width[i], credit_d0[i] = ks, kl, cfg.fixed_width_pts, c0
        if c0 <= 0.0:
            continue

        for step in range(1, cfg.path_trading_days + 1):
            j = i + step
            if j >= n:
                break
            sj, rj = spots[j], rates[j]
            if not (np.isfinite(sj) and sj > 0):
                continue

            rem_td = max(0, cfg.path_trading_days - step)
            rem_dte_cal = rem_td * (cfg.entry_dte_calendar / cfg.path_trading_days)
            t_rem = rem_dte_cal / 252.0

            a_iv_j = atm_iv_arr[j] if np.isfinite(atm_iv_arr[j]) else atm_iv_arr[i]
            v30_j = vix_arr[j] if np.isfinite(vix_arr[j]) else (a_iv_j * 100.0)
            v90_j = vix3m_arr[j] if np.isfinite(vix3m_arr[j]) else v30_j

            iv_rem = scaled_atm_iv_for_dte(a_iv_j, v30_j, v90_j, rem_dte_cal, cfg.ts_damping)
            slopej, curvj = skew_to_smile_params(skews[j], max(t_rem, 1.0 / 252.0))

            psj, _ = bs_put_price_and_delta(sj, ks, t_rem, smile_vol(sj, ks, iv_rem, slopej, curvj), rj, cfg.div_yield)
            plj, _ = bs_put_price_and_delta(sj, kl, t_rem, smile_vol(sj, kl, iv_rem, slopej, curvj), rj, cfg.div_yield)
            val_j = (psj - plj) * cfg.credit_haircut
            path_cols[f"pcs_val_d{step:02d}"][i] = val_j

            pnl_j = ((c0 - val_j - cfg.slippage_pts) * 100.0) * mult - total_comm
            if step == half_step:
                pnl_half[i] = pnl_j
            if step == two_wk_step:
                pnl_2wk[i] = pnl_j
            if step == four_wk_step:
                pnl_4wk[i] = pnl_j
            if step == cfg.path_trading_days:
                pnl_end[i] = pnl_j

    panel["k_short_20d"] = k_short
    panel["k_long_100w"] = k_long
    panel["pcs_width"] = width
    panel["pcs_entry_credit"] = credit_d0
    for col, arr in path_cols.items():
        panel[col] = arr
    panel["pnl_end_usd"] = pnl_end
    panel["pnl_half_usd"] = pnl_half
    panel["pnl_2wk_usd"] = pnl_2wk
    panel["pnl_4wk_usd"] = pnl_4wk
    return panel


def recompute_cached_hold_columns(panel: pd.DataFrame, cfg: PCSTenorConfig) -> pd.DataFrame:
    half_step = max(1, cfg.path_trading_days // 2)
    two_wk_step = max(1, cfg.path_trading_days - cfg.two_wk_td)
    four_wk_step = max(1, cfg.path_trading_days - cfg.four_wk_td)
    mult = float(max(1, cfg.num_contracts))
    total_comm = cfg.commission_usd * mult
    hc = float(cfg.credit_haircut)

    mapping = [
        (cfg.path_trading_days, "pnl_end_usd"),
        (half_step, "pnl_half_usd"),
        (two_wk_step, "pnl_2wk_usd"),
        (four_wk_step, "pnl_4wk_usd"),
    ]
    for step, target_col in mapping:
        val_col = f"pcs_val_d{step:02d}"
        if {"pcs_entry_credit", val_col}.issubset(panel.columns):
            c_eff = panel["pcs_entry_credit"] * hc
            v_exit = panel[val_col] * hc
            panel[target_col] = ((c_eff - v_exit - cfg.slippage_pts) * 100.0) * mult - total_comm
    return panel


def compute_scenario_metrics(
    dates: pd.Series,
    pnls: pd.Series,
    label: str,
    starting_capital: float,
    rf_annual: float,
    trades_per_year: float = 52.0,
) -> Tuple[dict, pd.DataFrame]:
    df = pd.DataFrame({"date": dates, "pnl": pnls}).dropna().sort_values("date").reset_index(drop=True)
    if df.empty:
        return {"Strategy Filter": label, "Trades": 0}, df

    df["cum_pnl"] = df["pnl"].cumsum()
    df["equity"] = starting_capital + df["cum_pnl"]
    equity_base = np.maximum(df["equity"].shift(1).fillna(starting_capital), starting_capital * 0.25)
    df["ret"] = df["pnl"] / equity_base
    df["peak_equity"] = df["equity"].cummax()
    df["dd_usd"] = df["equity"] - df["peak_equity"]
    dd_denom = np.maximum(df["peak_equity"], starting_capital * 0.25)
    df["dd_pct"] = (df["dd_usd"] / dd_denom) * 100.0

    n_trades = len(df)
    wins = df.loc[df["pnl"] > 0, "pnl"]
    losses = df.loc[df["pnl"] < 0, "pnl"]
    win_rate = (len(wins) / n_trades) * 100.0
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    total_pnl = float(df["pnl"].sum())
    ending_capital = starting_capital + total_pnl
    total_ret_pct = (total_pnl / starting_capital) * 100.0

    span_years = max((df["date"].max() - df["date"].min()).days / 365.25, 1.0 / 252.0)
    cagr = ((ending_capital / starting_capital) ** (1.0 / span_years) - 1.0) * 100.0 if ending_capital > 0 else np.nan

    rf_per_trade = (1.0 + rf_annual) ** (1.0 / trades_per_year) - 1.0
    excess = df["ret"] - rf_per_trade
    std_ret = float(df["ret"].std(ddof=1)) if n_trades > 1 else 0.0
    downside = df["ret"][df["ret"] < 0]
    down_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0

    sharpe = (float(excess.mean()) / std_ret) * math.sqrt(trades_per_year) if std_ret > 0 else np.nan
    sortino = (float(excess.mean()) / down_std) * math.sqrt(trades_per_year) if down_std > 0 else np.nan

    max_dd_usd = float(df["dd_usd"].min())
    max_dd_pct = float(df["dd_pct"].min())
    calmar = (cagr / abs(max_dd_pct)) if (np.isfinite(cagr) and max_dd_pct < 0) else np.nan

    metrics = {
        "Strategy Filter": label,
        "Trades": int(n_trades),
        "Win Rate %": round(win_rate, 2),
        "Mean Trade $": round(float(df["pnl"].mean()), 2),
        "Avg Win $": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "Avg Loss $": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "Profit Factor": round(profit_factor, 2) if np.isfinite(profit_factor) else np.inf,
        "Total P&L $": round(total_pnl, 2),
        "Ending Capital $": round(ending_capital, 2),
        "Total Return %": round(total_ret_pct, 2),
        "CAGR %": round(cagr, 2) if np.isfinite(cagr) else np.nan,
        "Sharpe": round(sharpe, 2) if np.isfinite(sharpe) else np.nan,
        "Sortino": round(sortino, 2) if np.isfinite(sortino) else np.nan,
        "Calmar": round(calmar, 2) if np.isfinite(calmar) else np.nan,
        "Max DD $": round(max_dd_usd, 2),
        "Max DD % (floored)": round(max_dd_pct, 2),
        "Worst 5% $": round(float(np.percentile(df["pnl"], 5)), 2),
    }
    return metrics, df


def compute_yearly_kpis(curve_df: pd.DataFrame, rf_annual: float, trades_per_year: float = 52.0) -> pd.DataFrame:
    if curve_df.empty:
        return pd.DataFrame()
    work = curve_df.copy()
    work["year"] = work["date"].dt.year
    rows = []
    for yr, g in work.groupby("year"):
        s = g["pnl"]
        wins = s[s > 0]
        cum = s.cumsum()
        dd_usd = float((cum - cum.cummax()).min())
        rf_per_trade = (1.0 + rf_annual) ** (1.0 / trades_per_year) - 1.0
        excess = g["ret"] - rf_per_trade
        std_ret = float(g["ret"].std(ddof=1)) if len(g) > 1 else 0.0
        sharpe = (float(excess.mean()) / std_ret) * math.sqrt(trades_per_year) if std_ret > 0 else np.nan
        rows.append({
            "Year": int(yr),
            "Trades": int(len(s)),
            "Win Rate %": round(float((s > 0).mean() * 100.0), 2),
            "Mean Trade $": round(float(s.mean()), 2),
            "Avg Win $": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "Total P&L $": round(float(s.sum()), 2),
            "Max Intra-Year DD $": round(dd_usd, 2),
            "Worst Trade $": round(float(s.min()), 2),
            "Sharpe": round(sharpe, 2) if np.isfinite(sharpe) else np.nan,
        })
    return pd.DataFrame(rows)


def build_9_strategy_filters(
    panel: pd.DataFrame,
    vix_threshold: float,
    hyg_dd_threshold_pct: float,
) -> List[Tuple[str, pd.Series]]:
    hyg_thr = hyg_dd_threshold_pct / 100.0
    is_mon = panel["date"].dt.dayofweek == 0
    vix_gt = panel["vix_close"] > vix_threshold
    vix_lt = panel["vix_close"] < vix_threshold
    hyg_gt = panel["hyg_dd_22d"].notna() & (panel["hyg_dd_22d"] > hyg_thr)
    hyg_lt = panel["hyg_dd_22d"].notna() & (panel["hyg_dd_22d"] <= hyg_thr)

    return [
        ("1) Every Monday (Unfiltered)", is_mon),
        (f"2) VIX > {vix_threshold:.0f}", is_mon & vix_gt),
        (f"3) VIX < {vix_threshold:.0f}", is_mon & vix_lt),
        (f"4) HYG > {hyg_dd_threshold_pct:.2f}%", is_mon & hyg_gt),
        (f"5) HYG <= {hyg_dd_threshold_pct:.2f}%", is_mon & hyg_lt),
        (f"6) VIX > {vix_threshold:.0f} & HYG > {hyg_dd_threshold_pct:.2f}%", is_mon & vix_gt & hyg_gt),
        (f"7) VIX > {vix_threshold:.0f} & HYG <= {hyg_dd_threshold_pct:.2f}%", is_mon & vix_gt & hyg_lt),
        (f"8) VIX < {vix_threshold:.0f} & HYG > {hyg_dd_threshold_pct:.2f}%", is_mon & vix_lt & hyg_gt),
        (f"9) VIX < {vix_threshold:.0f} & HYG <= {hyg_dd_threshold_pct:.2f}%", is_mon & vix_lt & hyg_lt),
    ]


def evaluate_tab_strategies(
    panel: pd.DataFrame,
    strategy_filters: List[Tuple[str, pd.Series]],
    pnl_col: str,
    starting_capital: float,
    rf_annual: float,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    rows = []
    curves: Dict[str, pd.DataFrame] = {}
    for label, mask in strategy_filters:
        filtered = panel.loc[mask]
        m, cdf = compute_scenario_metrics(
            filtered["date"], filtered[pnl_col], label, starting_capital, rf_annual, trades_per_year=52.0
        )
        rows.append(m)
        curves[label] = cdf
    return pd.DataFrame(rows), curves


def render_hold_tab(
    title: str,
    df_metrics: pd.DataFrame,
    curves: Dict[str, pd.DataFrame],
    starting_capital: float,
    rf_annual: float,
    tab_key: str,
) -> pd.DataFrame:
    st.subheader(title)
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    fig = go.Figure()
    for label, cdf in curves.items():
        if not cdf.empty:
            fig.add_trace(go.Scatter(x=cdf["date"], y=cdf["equity"], mode="lines", name=label))
    fig.update_layout(
        title=f"Equity Curves — {title} (Start: ${starting_capital:,.0f})",
        yaxis_title="Portfolio Value ($)",
        height=440,
    )
    st.plotly_chart(fig, use_container_width=True)

    available = [k for k, v in curves.items() if not v.empty]
    if available:
        selected = st.selectbox("Year-by-Year KPIs for Strategy Filter", available, index=0, key=f"yr_{tab_key}")
        yr_df = compute_yearly_kpis(curves[selected], rf_annual, trades_per_year=52.0)
        st.dataframe(yr_df, use_container_width=True, hide_index=True)
        return yr_df
    return pd.DataFrame()


def build_feedback_bundle(
    panel: pd.DataFrame,
    cfg: PCSTenorConfig,
    tabs_payload: Dict[str, pd.DataFrame],
    yearly_payload: Dict[str, pd.DataFrame],
    rf_annual: float,
    starting_capital: float,
    hyg_threshold_pct: float,
    vix_threshold: float,
) -> str:
    summary_obj: Dict[str, Any] = {
        "meta": {
            "tenor": cfg.dte_label,
            "entry_dte_calendar": cfg.entry_dte_calendar,
            "path_trading_days": cfg.path_trading_days,
            "num_contracts": int(cfg.num_contracts),
            "iv_anchor": "SPX atm_iv + damped VIX3M/VIX",
            "ts_damping": float(cfg.ts_damping),
            "credit_haircut": float(cfg.credit_haircut),
            "rows": int(len(panel)),
            "start_date": str(panel["date"].min().date()),
            "end_date": str(panel["date"].max().date()),
            "starting_capital": float(starting_capital),
            "fixed_width_pts": float(cfg.fixed_width_pts),
            "hyg_entry_threshold_pct": float(hyg_threshold_pct),
            "vix_threshold": float(vix_threshold),
            "rf_annual_pct": round(float(rf_annual * 100.0), 4),
            "commission_per_pcs_usd": float(cfg.commission_usd),
        },
        "hold_period_tabs": {tab: df.to_dict(orient="records") for tab, df in tabs_payload.items()},
        "yearly_kpis_selected": {tab: df.to_dict(orient="records") for tab, df in yearly_payload.items()},
    }
    return json.dumps(summary_obj, indent=2, default=str)


def make_offline_demo_data(years: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range(end="2026-12-25", periods=years * 252)
    atm_iv_arr = np.clip(0.15 + np.cumsum(rng.normal(0, 0.006, len(dates))), 0.10, 0.45)
    vix_arr = atm_iv_arr * 100.0 + 4.0
    vix3m_arr = np.clip(vix_arr + 1.5 + rng.normal(0, 0.6, len(dates)), 12.0, 60.0)
    rets = rng.normal(0.0004, 1.0, len(dates)) * (atm_iv_arr / math.sqrt(252.0))
    close = 3700.0 * np.exp(np.cumsum(rets))
    hyg_rets = rng.normal(0.0001, 0.004, len(dates)) - 0.15 * np.minimum(rets, 0.0)
    hyg_close = 82.0 * np.exp(np.cumsum(hyg_rets))
    spx = pd.DataFrame({"date": dates, "open": close, "high": close * 1.004, "low": close * 0.996, "close": close})
    iv = pd.DataFrame({"date": dates, "close": atm_iv_arr})
    vix = pd.DataFrame({"date": dates, "close": vix_arr})
    vix3m = pd.DataFrame({"date": dates, "close": vix3m_arr})
    skew = pd.DataFrame({"date": dates, "close": np.clip(135.0 + rng.normal(0, 8.0, len(dates)), 110.0, 160.0)})
    irx = pd.DataFrame({"date": dates, "close": np.full(len(dates), 4.33)})
    hyg = pd.DataFrame({"date": dates, "close": hyg_close})
    return spx, iv, skew, irx, vix, vix3m, hyg


# ============================================================
# Streamlit App UI
# ============================================================
st.set_page_config(page_title="SPX 45 & 90 DTE PCS — 9-Row Strategy Matrix", layout="wide")
st.title("SPX 45 & 90 DTE PCS — 9 Strategy Filters × 4 Hold Periods")

with st.sidebar:
    st.header("Portfolio & Strategy Settings")
    tenor_choice = st.radio("Active Tenor", ["45 DTE", "90 DTE"])
    num_contracts = st.number_input("Number of Contracts (PCS)", min_value=1, max_value=100, value=1, step=1)
    starting_capital = st.number_input("Starting Capital ($)", min_value=10000.0, max_value=100000000.0, value=100000.0, step=10000.0)
    fixed_width_pts = st.number_input("Fixed Spread Width (SPX pts)", min_value=10.0, max_value=300.0, value=100.0, step=5.0)
    lookback_years = st.number_input("Lookback Years", min_value=1, max_value=30, value=6, step=1)
    data_mode = st.radio("Data Source", ["Pull Live from IBKR (6Y)", "Load Existing CSV", "Offline Demo Data"])
    default_csv = "ibkr_6y_spx_pcs_90dte_100w_63d.csv" if tenor_choice == "90 DTE" else "ibkr_6y_spx_pcs_45dte_100w_32d.csv"
    csv_path = st.text_input("CSV Path", value=default_csv)
    force_recompute_csv = st.checkbox("Recompute strikes & paths from CSV", value=True)

    st.subheader("Smile & Calibration")
    ts_damping = st.slider("Term-Structure Damping (VIX3M/VIX)", min_value=0.0, max_value=1.0, value=0.35, step=0.05)
    credit_haircut = st.slider("Credit Calibration Multiplier", min_value=0.50, max_value=1.25, value=1.00, step=0.05)

    st.subheader("Entry Regime Thresholds")
    vix_threshold = st.number_input("VIX Split Threshold", min_value=10.0, max_value=40.0, value=20.0, step=1.0)
    hyg_dd_threshold_pct = st.number_input("HYG 22d Peak Drawdown Entry Filter (%)", min_value=-10.0, max_value=0.0, value=-0.87, step=0.05)

    st.subheader("IBKR Connection & Costs")
    ib_host = st.text_input("IBKR Host", value="127.0.0.1")
    ib_port = st.number_input("IBKR Port", value=7497, step=1)
    slippage_pts = st.number_input("Slippage per spread (SPX pts)", min_value=0.0, max_value=5.0, value=0.25, step=0.05)
    commission_usd = st.number_input("Commission per PCS entry ($)", min_value=0.0, max_value=25.0, value=3.50, step=0.50)

    st.subheader("Risk-Free Rate")
    use_rf_override = st.checkbox("Override IBKR IRX rate?", value=False)
    manual_rf_pct = st.number_input("Manual Risk-Free Rate (%)", min_value=0.0, max_value=10.0, value=4.33, step=0.05)

cfg = config_for_tenor(
    tenor=tenor_choice,
    lookback_years=int(lookback_years),
    fixed_width_pts=float(fixed_width_pts),
    slippage_pts=float(slippage_pts),
    commission_usd=float(commission_usd),
    num_contracts=int(num_contracts),
    ts_damping=float(ts_damping),
    credit_haircut=float(credit_haircut),
)
half_step = max(1, cfg.path_trading_days // 2)
two_wk_step = max(1, cfg.path_trading_days - cfg.two_wk_td)
four_wk_step = max(1, cfg.path_trading_days - cfg.four_wk_td)
end_day = cfg.path_trading_days

panel: Optional[pd.DataFrame] = None
rf_source_label = ""

if data_mode == "Pull Live from IBKR (6Y)":
    if st.button("Run IBKR 6Y Pull Now"):
        if not HAS_IBAPI:
            st.error("`ibapi` is not installed in this Python environment.")
        else:
            with st.spinner(f"Pulling {int(lookback_years)}Y of SPX, IV, VIX, VIX3M, SKEW, IRX, and HYG from IBKR..."):
                app = IBKRHistoricalClient()
                cid = random.randint(10000, 99999)
                app.connect(ib_host, int(ib_port), clientId=cid)
                th = threading.Thread(target=app.run, daemon=True)
                th.start()
                time.sleep(0.8)

                spx_ohlc = fetch_ibkr_6y_series(app, "SPX", "ADJUSTED_LAST", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                spx_iv = fetch_ibkr_6y_series(app, "SPX", "OPTION_IMPLIED_VOLATILITY", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                vix_df = fetch_ibkr_6y_series(app, "VIX", "ADJUSTED_LAST", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                vix3m_df = fetch_ibkr_6y_series(app, "VIX3M", "ADJUSTED_LAST", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                skew_df = fetch_ibkr_6y_series(app, "SKEW", "ADJUSTED_LAST", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                irx_df = fetch_ibkr_6y_series(app, "IRX", "ADJUSTED_LAST", sec_type="IND", exchange="CBOE", lookback_years=int(lookback_years))
                hyg_df = fetch_ibkr_6y_series(app, "HYG", "ADJUSTED_LAST", sec_type="STK", exchange="ARCA", lookback_years=int(lookback_years))
                app.disconnect()

                if spx_ohlc.empty or spx_iv.empty:
                    st.error("IBKR returned empty SPX OHLC or OPTION_IMPLIED_VOLATILITY data.")
                else:
                    panel = build_longitudinal_panel(spx_ohlc, spx_iv, skew_df, irx_df, vix_df, vix3m_df, hyg_df, cfg)
                    panel.to_csv(csv_path, index=False)
                    st.success(f"Saved {len(panel)} rows to `{csv_path}` (clientId={cid}).")
                    rf_source_label = "IBKR `IRX`"

elif data_mode == "Load Existing CSV":
    if os.path.exists(csv_path):
        raw_csv = pd.read_csv(csv_path)
        raw_csv["date"] = pd.to_datetime(raw_csv["date"])
        if "rf_rate" in raw_csv.columns:
            raw_csv["rf_rate"] = raw_csv["rf_rate"].apply(normalize_irx_to_decimal)
        if "atm_iv" in raw_csv.columns and raw_csv["atm_iv"].median() > 1.5:
            raw_csv["atm_iv"] = raw_csv["atm_iv"] / 100.0
        if "vix_close" not in raw_csv.columns:
            raw_csv["vix_close"] = raw_csv["atm_iv"] * 100.0
        if "vix3m_close" not in raw_csv.columns:
            raw_csv["vix3m_close"] = raw_csv["vix_close"]
        if force_recompute_csv and {"open", "high", "low", "close", "atm_iv"}.issubset(raw_csv.columns):
            spx_df = raw_csv[["date", "open", "high", "low", "close"]].copy()
            iv_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["atm_iv"]})
            skew_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["skew"]}) if "skew" in raw_csv.columns else pd.DataFrame()
            irx_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["rf_rate"]}) if "rf_rate" in raw_csv.columns else pd.DataFrame()
            vix_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["vix_close"]})
            vix3m_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["vix3m_close"]})
            hyg_df = pd.DataFrame({"date": raw_csv["date"], "close": raw_csv["hyg_close"]}) if "hyg_close" in raw_csv.columns else pd.DataFrame()
            panel = build_longitudinal_panel(spx_df, iv_df, skew_df, irx_df, vix_df, vix3m_df, hyg_df, cfg)
        else:
            panel = raw_csv
            if "hyg_dd_22d" not in panel.columns and "hyg_close" in panel.columns:
                hyg_peak = panel["hyg_close"].rolling(22, min_periods=1).max()
                panel["hyg_dd_22d"] = (panel["hyg_close"] / hyg_peak) - 1.0
            panel = recompute_cached_hold_columns(panel, cfg)
        rf_source_label = "CSV (recomputed)" if force_recompute_csv else "CSV (cached columns)"
    else:
        st.error(f"File not found: `{csv_path}`.")

else:
    spx, iv, skew, irx, vix, vix3m, hyg = make_offline_demo_data(years=int(lookback_years))
    panel = build_longitudinal_panel(spx, iv, skew, irx, vix, vix3m, hyg, cfg)
    rf_source_label = "Demo placeholder (`4.33%`)"

if panel is not None and not panel.empty:
    if use_rf_override:
        rf_annual = float(np.clip(manual_rf_pct / 100.0, 0.0, 0.10))
        rf_source_label = f"Manual override ({rf_annual * 100:.2f}%)"
    elif "rf_rate" in panel.columns and panel["rf_rate"].notna().any():
        rf_annual = float(np.clip(panel["rf_rate"].dropna().mean(), 0.0, 0.10))
    else:
        rf_annual = float(np.clip(manual_rf_pct / 100.0, 0.0, 0.10))

    st.caption(
        f"**Tenor:** `{cfg.dte_label}` (`d{end_day}` full | `d{half_step}` 50% | `d{two_wk_step}` -2w | `d{four_wk_step}` -4w) | "
        f"**Contracts:** `{cfg.num_contracts}` | "
        f"**TS Damping:** `{cfg.ts_damping:.2f}` | "
        f"**Haircut:** `{cfg.credit_haircut:.2f}x` | "
        f"**Width:** `{fixed_width_pts:.0f} pts` | "
        f"**Source:** `{rf_source_label}` | "
        f"**Span:** `{panel['date'].min().date()}` → `{panel['date'].max().date()}`"
    )

    strategy_filters = build_9_strategy_filters(panel, vix_threshold, hyg_dd_threshold_pct)
    tab_defs = [
        (f"Held Entire Period (d{end_day})", "pnl_end_usd", f"Held Entire Period — d0 to d{end_day} ({cfg.dte_label})"),
        (f"Held 50% of Time (d{half_step})", "pnl_half_usd", f"Held 50% of Time — d0 to d{half_step} ({cfg.dte_label})"),
        (f"Held Until 2 Weeks to Expiry (d{two_wk_step})", "pnl_2wk_usd", f"Held Until 2 Weeks Before Expiry — d0 to d{two_wk_step} ({cfg.dte_label})"),
        (f"Held Until 4 Weeks to Expiry (d{four_wk_step})", "pnl_4wk_usd", f"Held Until 4 Weeks Before Expiry — d0 to d{four_wk_step} ({cfg.dte_label})"),
    ]

    tabs = st.tabs([t[0] for t in tab_defs])
    all_tabs_metrics: Dict[str, pd.DataFrame] = {}
    all_tabs_yearly: Dict[str, pd.DataFrame] = {}

    for tab, (tab_key, pnl_col, heading) in zip(tabs, tab_defs):
        with tab:
            df_m, curves = evaluate_tab_strategies(panel, strategy_filters, pnl_col, starting_capital, rf_annual)
            yr_df = render_hold_tab(heading, df_m, curves, starting_capital, rf_annual, tab_key)
            all_tabs_metrics[tab_key] = df_m
            if not yr_df.empty:
                all_tabs_yearly[tab_key] = yr_df

    st.divider()
    bundle_json = build_feedback_bundle(
        panel=panel,
        cfg=cfg,
        tabs_payload=all_tabs_metrics,
        yearly_payload=all_tabs_yearly,
        rf_annual=rf_annual,
        starting_capital=starting_capital,
        hyg_threshold_pct=hyg_dd_threshold_pct,
        vix_threshold=vix_threshold,
    )
    st.download_button(
        "Download LLM Feedback Bundle (JSON)",
        data=bundle_json,
        file_name=f"spx_pcs_{cfg.entry_dte_calendar}dte_{cfg.num_contracts}x_9row_4tab.json",
        mime="application/json",
    )
    with st.expander("Copy-Paste Feedback Bundle"):
        st.code(bundle_json, language="json")