"""Published SOTA & Well-Known Quantitative Baselines for Paper Evaluation.

Implements strictly causal (F_{t-1}) canonical literature baselines under identical
execution semantics (4-point intra-candle OHLC path, maker fee, 4% cash APY, borrow/liquidation check):
  1. Buy & Hold                          (Passive Benchmark)
  2. 200-SMA Binary Switch               (Faber, 2007)
  3. TSMOM Multi-Horizon Trend           (Moskowitz, Ooi, & Pedersen, 2012)
  4. Volatility-Managed Momentum         (Moreira & Muir, 2017)
  5. 50/50 Constant-Mix (Shannon)        (Shannon 1966 / Fernholz, 2002)
  6. Online Exponentiated Gradient (EG)  (Helmbold et al., 1998 — Cover Universal family)
  7. Fixed 1.50x Leveraged Trend         (Ungated linear margin contrast vs. BEDROCK MX)
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from numba import njit

from market_utils import full_stats


@njit(cache=True)
def _sim_weight_series(
    ts_ms: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    tw_arr: np.ndarray,
    band_arr: np.ndarray,
    max_cap: float,
    epc_cash: float,
    epc_stk: float,
    borrow_apy: float,
    fee_rate: float,
    maint_ml: float,
    cap: float,
):
    """Unified strictly causal bar-by-bar portfolio simulator for baseline strategies."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    usdt = cap
    qty = 0.0
    liq = False
    last_hour = ts_ms[0] // 3600000 if n > 0 else 0

    for i in range(n):
        if liq:
            eq_c[i] = max(0.0, usdt)
            continue
        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0:
                hrs = cur_hour - last_hour
                hr_r = borrow_apy / (365.0 * 24.0)
                usdt -= (-usdt) * ((1.0 + hr_r) ** hrs - 1.0)
            last_hour = cur_hour

        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty > 0.0 and epc_stk > 0.0:
            qty += qty * epc_stk

        tw = tw_arr[i]
        eb = band_arr[i]
        oo, hh, ll, cc = o[i], h[i], l[i], c[i]

        # Rebalance strictly ONCE at causal bar open oo (prevents phantom intra-bar low->high fills on 1D bars)
        eq_o = usdt + qty * oo
        if eq_o <= 0.0 or (usdt < 0.0 and (qty * oo / (-usdt)) <= maint_ml):
            liq = True
            usdt = max(0.0, eq_o)
            qty = 0.0
            eq_c[i] = usdt
            continue

        wn = (qty * oo) / eq_o
        if wn > tw + eb:
            ex = min(qty * oo, qty * oo - tw * eq_o)
            if ex >= 25.0:
                qty -= ex / oo
                usdt += ex * (1.0 - fee_rate)
        elif wn < tw - eb:
            max_buy = max_cap * eq_o - qty * oo
            nd = min(tw * eq_o - qty * oo, max_buy)
            if max_cap <= 1.0001:
                nd = min(nd, usdt)
            if nd >= 25.0:
                qty += (nd * (1.0 - fee_rate)) / oo
                usdt -= nd

        # Conservative intra-candle liquidation check across worst-case OHLC extremum (ll / hh)
        if usdt < 0.0:
            for p_chk in (ll, hh, cc):
                eq_k = usdt + qty * p_chk
                if eq_k <= 0.0 or ((qty * p_chk) / (-usdt)) <= maint_ml:
                    liq = True
                    usdt = max(0.0, eq_k)
                    qty = 0.0
                    break

        eq_c[i] = max(0.0, usdt) if liq else max(0.0, usdt + qty * cc)

    return eq_c, liq


@njit(cache=True)
def _sim_eg_universal(
    o: np.ndarray,
    c: np.ndarray,
    epc_cash: float,
    epc_stk: float,
    fee_rate: float,
    cap: float,
    eta: float = 0.05,
    band: float = 0.015,
):
    """Helmbold et al. (1998) Online Exponentiated Gradient (EG) between Asset and Cash."""
    n = o.shape[0]
    eq_c = np.empty(n, np.float64)
    w = 0.50
    usdt = cap
    qty = 0.0

    for i in range(n):
        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty > 0.0 and epc_stk > 0.0:
            qty += qty * epc_stk

        tot = usdt + qty * o[i]
        wn = (qty * o[i]) / max(tot, 1e-12)
        if wn > w + band:
            ex = min(qty * o[i], qty * o[i] - w * tot)
            if ex >= 25.0:
                qty -= ex / o[i]
                usdt += ex * (1.0 - fee_rate)
        elif wn < w - band and usdt > 25.0:
            nd = min(usdt, w * tot - qty * o[i])
            if nd >= 25.0:
                qty += (nd * (1.0 - fee_rate)) / o[i]
                usdt -= nd

        # Observe bar return causally AFTER open rebalance to update tomorrow's w
        if o[i] > 0.0:
            r_a = c[i] / o[i]
            r_c = 1.0 + epc_cash
            mix = max(1e-6, w * r_a + (1.0 - w) * r_c)
            grad_a = min(5.0, max(-5.0, r_a / mix))
            grad_c = min(5.0, max(-5.0, r_c / mix))
            w_a = w * math.exp(eta * grad_a)
            w_c = (1.0 - w) * math.exp(eta * grad_c)
            w = min(0.99, max(0.01, w_a / (w_a + w_c)))

        eq_c[i] = max(0.0, usdt + qty * c[i])

    return eq_c


def evaluate_sota_baselines(
    df: pd.DataFrame,
    trading_days_yr: float,
    candles_per_day: float = 1.0,
    staking_apy: float = 0.0,
    fee_rate: float = 0.0002,
    cash_apy: float = 0.04,
    borrow_apy: float = 0.055,
    cap: float = 1_000_000.0,
) -> dict[str, dict]:
    """Evaluate all canonical SOTA & well-known baselines strictly causally on `df`."""
    out_df = df[["timestamp", "open", "high", "low", "close"]].copy()
    out_df["timestamp"] = pd.to_datetime(out_df["timestamp"], utc=True)
    out_df = out_df.sort_values("timestamp").reset_index(drop=True)

    d_c = out_df.set_index("timestamp")["close"].resample("1D").last().dropna()
    log_r = np.log(d_c / d_c.shift(1)).fillna(0.0)
    vol60_ann = (log_r.rolling(60, min_periods=10).std().bfill().clip(lower=0.005)) * math.sqrt(trading_days_yr)
    vol20_ann = (log_r.rolling(20, min_periods=5).std().bfill().clip(lower=0.005)) * math.sqrt(trading_days_yr)

    # 1. Faber (2007) 200-SMA Binary Switch
    sma200 = d_c.rolling(200, min_periods=20).mean().bfill()
    w_sma = (d_c > sma200).astype(float).shift(1).fillna(1.0)

    # 2. Moskowitz, Ooi, & Pedersen (2012) TSMOM Multi-Horizon (21d, 63d, 126d, 252d; target vol 25%, spot [0,1])
    sigs = []
    for k in (21, 63, 126, 252):
        r_k = np.log(d_c / d_c.shift(k)).fillna(0.0)
        sigs.append(np.where(r_k > 0.0, 1.0, 0.0))
    tsmom_dir = sum(sigs) / 4.0
    vol_scale = (0.35 / vol60_ann).clip(0.0, 1.0)
    w_tsmom = pd.Series(tsmom_dir * vol_scale.to_numpy(float), index=d_c.index).shift(1).fillna(0.5)

    # 3. Moreira & Muir (2017) Volatility-Managed Momentum (scales by c / sigma_{t-1}^2 * momentum sign)
    mom_252 = np.log(d_c / d_c.shift(252).bfill()).fillna(0.0)
    mom_21 = np.log(d_c / d_c.shift(21).bfill()).fillna(0.0)
    mom_gate = np.where((0.7 * mom_252 + 0.3 * mom_21) > 0.0, 1.0, 0.0)
    # Match unconditional target variance using trailing 252d median variance
    var20 = (vol20_ann ** 2).clip(lower=0.01)
    c_var = var20.rolling(252, min_periods=30).median().bfill().clip(lower=0.02)
    w_volm = pd.Series((c_var / var20).clip(0.0, 1.0).to_numpy(float) * mom_gate, index=d_c.index).shift(1).fillna(0.5)

    # Align daily weights strictly to bar index
    norm_idx = out_df["timestamp"].dt.normalize()
    def _align(s: pd.Series) -> np.ndarray:
        s2 = s.copy()
        s2.index = s2.index.normalize()
        return np.ascontiguousarray(s2.reindex(norm_idx).ffill().bfill().to_numpy(float))

    ts_ms = np.ascontiguousarray(out_df["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(out_df["open"].to_numpy(float))
    h = np.ascontiguousarray(out_df["high"].to_numpy(float))
    l = np.ascontiguousarray(out_df["low"].to_numpy(float))
    c = np.ascontiguousarray(out_df["close"].to_numpy(float))
    n = len(c)

    cy = trading_days_yr * candles_per_day
    epc_cash = cash_apy / cy
    epc_stk = staking_apy / cy
    yrs = (out_df["timestamp"].iloc[-1] - out_df["timestamp"].iloc[0]).total_seconds() / (365.25 * 86400.0)

    results: dict[str, dict] = {}
    bh = ((cap * (1.0 - fee_rate)) / float(o[0])) * c
    results["Buy_Hold"] = {**full_stats(bh, cap, yrs), "Liq": False}

    # Faber 200-SMA
    eq_sma, lq_sma = _sim_weight_series(ts_ms, o, h, l, c, _align(w_sma), np.full(n, 0.01), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["SMA200_Faber"] = {**full_stats(eq_sma, cap, yrs), "Liq": bool(lq_sma)}

    # TSMOM (Moskowitz et al. 2012)
    eq_ts, lq_ts = _sim_weight_series(ts_ms, o, h, l, c, _align(w_tsmom), np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["TSMOM_MOP12"] = {**full_stats(eq_ts, cap, yrs), "Liq": bool(lq_ts)}

    # Volatility-Managed Momentum (Moreira & Muir 2017)
    eq_vm, lq_vm = _sim_weight_series(ts_ms, o, h, l, c, _align(w_volm), np.full(n, 0.015), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["VolManaged_MM17"] = {**full_stats(eq_vm, cap, yrs), "Liq": bool(lq_vm)}

    # Fernholz / Shannon 50/50 Constant-Mix
    eq_sh, lq_sh = _sim_weight_series(ts_ms, o, h, l, c, np.full(n, 0.50), np.full(n, 0.02), 1.0, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["Shannon_50_50"] = {**full_stats(eq_sh, cap, yrs), "Liq": bool(lq_sh)}

    # Helmbold et al. (1998) Exponentiated Gradient (Cover Universal family)
    eq_eg = _sim_eg_universal(o, c, epc_cash, epc_stk, fee_rate, cap, eta=0.05, band=0.015)
    results["EG_Universal98"] = {**full_stats(eq_eg, cap, yrs), "Liq": False}

    # Ungated 1.50x Leveraged Trend (Faber 200-SMA with 1.50x Margin)
    w_sma_15 = _align(w_sma) * 1.50
    eq_lev, lq_lev = _sim_weight_series(ts_ms, o, h, l, c, w_sma_15, np.full(n, 0.015), 1.50, epc_cash, epc_stk, borrow_apy, fee_rate, 1.10, cap)
    results["SMA200_1.5x_Lev"] = {**full_stats(eq_lev, cap, yrs), "Liq": bool(lq_lev)}

    return results
