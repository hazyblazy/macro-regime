#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 25 15:20:58 2026

@author: drashtigehlot
"""
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from ibapi.client import EClient
from ibapi.contract import Contract
from ibapi.wrapper import EWrapper


@dataclass
class ZeroDTERegime:
    spot: float
    vwap: float
    rv_annualized: float
    iv_annualized: float
    gamma_flip: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    net_gex_total: float
    unsigned_gex_total: float
    flow_gex_total: float
    stock_regime: str
    flow_regime: str
    aligned: bool
    regime: str
    entry_allowed: bool
    veto_reasons: list[str] = field(default_factory=list)
    bias_note: str = ""
    spx_trade_idea: dict = field(default_factory=dict)


class IBKRESClient(EWrapper, EClient):
    def __init__(self):
        EWrapper.__init__(self)
        EClient.__init__(self, self)
        self.bars: list[dict] = []
        self.done_event = threading.Event()

    def historicalData(self, reqId, bar):
        self.bars.append({
            "time": bar.date,
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
        })

    def historicalDataEnd(self, reqId, start, end):
        self.done_event.set()

    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        if errorCode not in (2104, 2106, 2158):
            print(f"[IBKR {errorCode}] {errorString}")


def fetch_es_intraday_ibkr(
    expiry_yyyymm: str,
    duration_str: str = "1 D",
    bar_size: str = "5 mins",
    host: str = "127.0.0.1",
    port: int = 7497,
    timeout_s: float = 8.0,
) -> pd.DataFrame:
    app = IBKRESClient()
    client_id = random.randint(10000, 99999)
    app.connect(host, port, clientId=client_id)

    t = threading.Thread(target=app.run, daemon=True)
    t.start()
    time.sleep(0.8)

    contract = Contract()
    contract.symbol = "ES"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"
    contract.lastTradeDateOrContractMonth = expiry_yyyymm

    req_id = random.randint(1, 100000)
    app.reqHistoricalData(
        reqId=req_id,
        contract=contract,
        endDateTime="",
        durationStr=duration_str,
        barSizeSetting=bar_size,
        whatToShow="ADJUSTED_LAST",
        useRTH=0,
        formatDate=1,
        keepUpToDate=False,
        chartOptions=[],
    )
    app.done_event.wait(timeout=timeout_s)
    app.disconnect()

    if not app.bars:
        return pd.DataFrame()

    df = pd.DataFrame(app.bars)
    df["typical"] = (df["high"] + df["low"] + df["close"]) / 3.0
    vol_sum = df["volume"].replace(0, np.nan).cumsum()
    df["vwap"] = (df["typical"] * df["volume"]).cumsum() / vol_sum
    df["vwap"] = df["vwap"].ffill().fillna(df["close"])
    return df


def compute_rv_annualized(closes: pd.Series, window: int = 30, bars_per_day: int = 78) -> float:
    rets = np.log(closes / closes.shift(1)).dropna().tail(window)
    if len(rets) < 5:
        return 0.0
    return float(rets.std(ddof=1) * math.sqrt(bars_per_day * 252))


def compute_0dte_gex(
    chain_df: pd.DataFrame,
    spot: float,
    multiplier: float = 100.0,
    dealer_sign: float = -1.0,
    call_sign: float = -1.0,
    put_sign: float = 1.0,
) -> pd.DataFrame:
    df = chain_df.copy()
    df["strike"] = df["strike"].astype(float)
    df["oi"] = df["oi"].astype(float)
    df["gamma"] = df["gamma"].astype(float)
    df["right"] = df["right"].astype(str).str.upper().str.strip().str[0]

    right_mult = np.where(df["right"] == "C", call_sign, put_sign)
    scale = multiplier * (spot ** 2) * 0.01

    df["unsigned_gex"] = df["gamma"] * df["oi"] * scale
    df["gex"] = dealer_sign * right_mult * df["unsigned_gex"]

    if "volume" in df.columns:
        agg = df["aggressor_sign"].astype(float) if "aggressor_sign" in df.columns else -right_mult
        df["flow_gex"] = agg * df["gamma"] * df["volume"].astype(float) * scale
    else:
        df["flow_gex"] = 0.0

    piv = df.pivot_table(
        index="strike",
        columns="right",
        values=["gex", "unsigned_gex", "flow_gex"],
        aggfunc="sum",
        fill_value=0.0,
    )
    call_gex = piv[("gex", "C")] if ("gex", "C") in piv.columns else 0.0
    put_gex = piv[("gex", "P")] if ("gex", "P") in piv.columns else 0.0
    call_raw = piv[("unsigned_gex", "C")] if ("unsigned_gex", "C") in piv.columns else 0.0
    put_raw = piv[("unsigned_gex", "P")] if ("unsigned_gex", "P") in piv.columns else 0.0
    flow_net = piv["flow_gex"].sum(axis=1) if "flow_gex" in piv.columns.get_level_values(0) else 0.0

    out = pd.DataFrame({
        "strike": piv.index.astype(float),
        "call_gex": np.asarray(call_gex, dtype=float),
        "put_gex": np.asarray(put_gex, dtype=float),
        "net_gex": np.asarray(call_gex + put_gex, dtype=float),
        "unsigned_gex": np.asarray(call_raw + put_raw, dtype=float),
        "flow_gex": np.asarray(flow_net, dtype=float),
    }).sort_values("strike").reset_index(drop=True)
    out["cum_net_gex"] = out["net_gex"].cumsum()
    return out


def find_gamma_flip(gex_curve: pd.DataFrame) -> Optional[float]:
    strikes = gex_curve["strike"].to_numpy(dtype=float)
    cum = gex_curve["cum_net_gex"].to_numpy(dtype=float)
    for i in range(len(strikes) - 1):
        if cum[i] == 0:
            return float(strikes[i])
        if (cum[i] < 0 and cum[i + 1] > 0) or (cum[i] > 0 and cum[i + 1] < 0):
            denom = cum[i + 1] - cum[i]
            frac = -cum[i] / denom if denom != 0 else 0.5
            return float(strikes[i] + frac * (strikes[i + 1] - strikes[i]))
    return None


def _label_regime(above_flip: bool, above_vwap: bool, vrp_pos: bool) -> str:
    if above_flip and vrp_pos:
        return "0DTE PIN / MEAN-REVERT"
    if (not above_flip) and above_vwap:
        return "NEG-GEX UPSIDE SQUEEZE"
    if (not above_flip) and (not above_vwap):
        return "NEG-GEX DOWNTREND / AIR-POCKET"
    return "TRANSITION / CHOP"


def suggest_spx_trade(regime: str, spot: float, put_wall: Optional[float], call_wall: Optional[float]) -> dict:
    step = 5.0
    pw = round((put_wall if put_wall is not None else spot - 35.0) / step) * step
    cw = round((call_wall if call_wall is not None else spot + 35.0) / step) * step
    if regime == "0DTE PIN / MEAN-REVERT":
        return {
            "structure": "SPX 0DTE Iron Condor (5-pt wings)",
            "legs": f"Put {pw-5}/{pw-10} & Call {cw+5}/{cw+10}",
            "invalidation": "2x 5m closes below gamma_flip with spot < VWAP, or 1.5x credit stop",
        }
    if regime == "NEG-GEX UPSIDE SQUEEZE":
        return {
            "structure": "SPX 0DTE Call Debit Spread / BWB",
            "legs": f"Buy {round(spot/step)*step} / Sell {cw}",
            "invalidation": "Loss of VWAP acceptance on expanding volume",
        }
    if regime == "NEG-GEX DOWNTREND / AIR-POCKET":
        return {
            "structure": "SPX 0DTE Put Debit Spread (defined risk)",
            "legs": f"Buy {round(spot/step)*step} / Sell {pw}",
            "invalidation": "Reclaim & hold above VWAP + gamma_flip",
        }
    return {
        "structure": "Stand Down / Cut Size",
        "legs": "Flat or micro defined-risk hedge only",
        "invalidation": "Wait for OI & flow regime alignment",
    }


def classify_0dte_regime(
    gex_curve: pd.DataFrame,
    es_df: pd.DataFrame,
    iv_annualized: float,
    spx_basis: float = 0.0,
    snapshot_age_s: float = 0.0,
    max_snapshot_age_s: float = 300.0,
    minutes_to_close: float = 180.0,
) -> ZeroDTERegime:
    es_spot = float(es_df["close"].iloc[-1])
    spx_spot = es_spot + spx_basis
    vwap = float(es_df["vwap"].iloc[-1]) + spx_basis
    rv = compute_rv_annualized(es_df["close"])

    flip = find_gamma_flip(gex_curve)
    call_wall = float(gex_curve.loc[gex_curve["call_gex"].abs().idxmax(), "strike"]) if len(gex_curve) else None
    put_wall = float(gex_curve.loc[gex_curve["put_gex"].abs().idxmax(), "strike"]) if len(gex_curve) else None
    net_total = float(gex_curve["net_gex"].sum()) if len(gex_curve) else 0.0
    unsigned_total = float(gex_curve["unsigned_gex"].sum()) if len(gex_curve) else 0.0
    flow_total = float(gex_curve["flow_gex"].sum()) if len(gex_curve) else 0.0

    above_flip = (flip is None) or (spx_spot >= flip)
    above_vwap = spx_spot >= vwap
    vrp_pos = iv_annualized >= rv

    stock_regime = _label_regime(above_flip, above_vwap, vrp_pos)
    flow_above_flip = flow_total >= 0
    flow_regime = _label_regime(flow_above_flip, above_vwap, vrp_pos)
    aligned = stock_regime == flow_regime

    vetoes: list[str] = []
    if snapshot_age_s > max_snapshot_age_s:
        vetoes.append(f"Stale chain snapshot ({snapshot_age_s:.0f}s > {max_snapshot_age_s:.0f}s)")
    if rv > 0 and iv_annualized > 0 and rv > 1.15 * iv_annualized:
        vetoes.append(f"RV/IV spike (RV {rv*100:.1f}% > 1.15x IV {iv_annualized*100:.1f}%)")
    if minutes_to_close < 60:
        vetoes.append(f"Pin/gamma cutoff ({minutes_to_close:.0f}m to close)")

    regime = stock_regime if aligned else "TRANSITION / CHOP"
    idea = suggest_spx_trade(regime, spx_spot, put_wall, call_wall)
    note = (
        f"Aligned ({stock_regime}). " if aligned else f"Divergence: OI={stock_regime} vs Flow={flow_regime}. "
    ) + f"Heuristic GEX only (no audited dealer book); SPX trade: {idea['structure']}."

    return ZeroDTERegime(
        spot=spx_spot,
        vwap=vwap,
        rv_annualized=rv,
        iv_annualized=iv_annualized,
        gamma_flip=flip,
        call_wall=call_wall,
        put_wall=put_wall,
        net_gex_total=net_total,
        unsigned_gex_total=unsigned_total,
        flow_gex_total=flow_total,
        stock_regime=stock_regime,
        flow_regime=flow_regime,
        aligned=aligned,
        regime=regime,
        entry_allowed=(len(vetoes) == 0 and aligned),
        veto_reasons=vetoes,
        bias_note=note,
        spx_trade_idea=idea,
    )


def make_mock_0dte_data(spot: float = 6050.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n = 78
    idx = pd.date_range("2026-12-25 09:30", periods=n, freq="5min")
    rets = rng.normal(0.0, 0.0008, size=n)
    closes = spot * np.exp(np.cumsum(rets)) * (spot / (spot * np.exp(np.cumsum(rets))[-1]))
    highs = closes * (1 + rng.uniform(0.0002, 0.0012, size=n))
    lows = closes * (1 - rng.uniform(0.0002, 0.0012, size=n))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    vols = rng.integers(1500, 12000, size=n).astype(float)

    es_df = pd.DataFrame({
        "time": idx, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols
    })
    es_df["typical"] = (es_df["high"] + es_df["low"] + es_df["close"]) / 3.0
    es_df["vwap"] = (es_df["typical"] * es_df["volume"]).cumsum() / es_df["volume"].cumsum()

    strikes = np.arange(round(spot - 120, -1), round(spot + 125, -1), 5.0)
    rows = []
    for k in strikes:
        dist = (k - spot) / 40.0
        gamma = 0.018 * np.exp(-0.5 * dist ** 2)
        call_oi = max(200, int(18000 * np.exp(-0.5 * ((k - (spot + 35)) / 30) ** 2) + rng.integers(0, 1500)))
        put_oi = max(200, int(21000 * np.exp(-0.5 * ((k - (spot - 30)) / 30) ** 2) + rng.integers(0, 1500)))
        rows.append({"strike": k, "right": "C", "oi": call_oi, "volume": int(call_oi * 0.25), "gamma": gamma})
        rows.append({"strike": k, "right": "P", "oi": put_oi, "volume": int(put_oi * 0.25), "gamma": gamma})

    return es_df, pd.DataFrame(rows)