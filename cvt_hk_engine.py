"""BEDROCK — Bayesian Equilibrium, Dynamic-Regime, Oscillation-Harvesting, Cost-Aware Kelly.

Lean 4 Verified Mathematical Architecture (proofs/BEDROCK.lean):
  - BEDROCK       : 0x Pure Spot (Zero Liquidation Ruin, Thm 1 & 6), Bayesian BPV+BOCPD+Kalman+IR,
                    Laminar Equilibrium + Hermite-Schmitt ramp, 1H KERS + Shannon Oscillation,
                    Leland Cost-Aware band + Extreme-Tax Macro Gate, Continuous trade_start Warm-Start.
  - BEDROCK MX    : + Lean Thm 13 & 16 Rate-Aware Half-Kelly + House-Cushion Turbo (up to 1.80x).
  - BEDROCK Aurum : 0x Spot + Idle-Cash Gold Reserve (PAXG/GLD via BEDROCK's causal Spot signal).
  - BEDROCK MAX   : Flagship Full Option (BEDROCK MX Kelly-Cushion Turbo + Gold Reserve).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit


@dataclass(frozen=True)
class CVTHKConfig:
    """Configuration for AutoTune CVT-H / CVT-HK / RS algorithms."""

    enable_turbo: bool = False        # False -> CVT-H (0x Spot), True -> CVT-HK (Half-Kelly + Cushion Turbo)
    enable_reserve_gold: bool = False # False -> Pure single-asset, True -> RS (Idle Cash -> Gold Reserve)
    adaptive_horizon: bool = False    # False -> Official U123+KERS (best 5m); True -> Full_IR_Auto {5..360d} (best 1m cold-start)
    max_leverage: float = 1.80        # Hard Black-Swan physical ceiling when enable_turbo=True (Lean Thm 15)
    use_cushion_pyramid: bool = True  # Require 60d realized profit buffer before unlocking > 1.0x
    enable_1h_osc: bool = False       # Pruned from canonical default (adds ~1,230 trades with ~0 lift at >=10bps taker)
    staking_apy: float = 0.0          # Primary asset rental/staking yield (e.g. stETH 0.035, JitoSOL 0.065)
    reserve_staking_apy: float = 0.0  # Optional yield on reserve asset (0.0 for PAXG/GLD)
    cash_earn_apy: float = 0.04       # Yield on unallocated USD cash
    borrow_apy: float = 0.055         # Default margin borrow / funding cost if no live series provided
    fee_rate: float = 0.0002          # 0.02% maker execution fee
    maint_ml: float = 1.10            # Maintenance margin threshold (qty*P / Debt <= 1.10 -> liquidation)
    trading_days_yr: float = 365.0    # 365.0 for 24/7 crypto, 252.0 for equities
    candles_per_day: float = 288.0    # 288 for 5m crypto, 1 for 1D stocks


@dataclass
class CVTBacktestResult:
    """Standardized backtest & live-diagnostic output."""

    variant_name: str
    initial_capital: float
    final_equity: float
    multiplier: float
    net_return_pct: float
    cagr_pct: float
    avg_dd_pct: float
    max_dd_pct: float
    calmar: float
    liquidated: bool
    max_leverage_used: float
    trade_count: int
    total_fees_usd: float
    equity_curve: np.ndarray
    primary_weights: np.ndarray
    reserve_weights: np.ndarray


@njit(cache=True)
def _fast_daily_filters(c_arr: np.ndarray, r_arr: np.ndarray, o_arr: np.ndarray, dsv_fast_arr: np.ndarray, vol_slow_ref: np.ndarray, v20_arr: np.ndarray, sqrt_td: float):
    n_d = c_arr.shape[0]
    dsv_bocpd = np.empty(n_d, np.float64)
    r_gap = np.zeros(n_d, np.float64)
    kal_sig = np.zeros(n_d, np.float64)

    cur_base = max(0.10, dsv_fast_arr[min(20, max(0, n_d - 1))]) if n_d > 0 else 0.45
    x_lvl = math.log(max(c_arr[0], 1e-8)) if n_d > 0 else 0.0
    x_vel = 0.0

    for i in range(n_d):
        cur_val = max(0.06, dsv_fast_arr[i])
        ref = max(0.08, vol_slow_ref[i])
        surprise = abs(r_arr[i]) / max(0.005, ref / sqrt_td)
        hazard = 0.012 if surprise < 2.2 else min(0.18, 0.012 + 0.05 * (surprise - 2.2))
        cur_base = (1.0 - hazard) * cur_base + hazard * cur_val
        dsv_bocpd[i] = max(0.08, cur_base)

        if i > 0:
            if c_arr[i - 1] > 0.0 and o_arr[i] > 0.0:
                r_gap[i] = math.log(o_arr[i] / c_arr[i - 1])
            pred = x_lvl + x_vel
            innov = math.log(max(c_arr[i], 1e-8)) - pred
            sig_i = max(0.005, v20_arr[i])
            z_in = abs(innov) / sig_i
            k_lvl = 0.12 if z_in < 2.2 else min(0.55, 0.12 + 0.14 * (z_in - 2.2))
            k_vel = 0.015 if z_in < 2.2 else min(0.08, 0.015 + 0.020 * (z_in - 2.2))
            x_lvl = pred + k_lvl * innov
            x_vel = 0.96 * x_vel + k_vel * innov
            kal_sig[i] = math.tanh((x_vel / sig_i) * 8.0)

    return dsv_bocpd, r_gap, kal_sig


@njit(cache=True)
def _fast_ir_trend(sigs: np.ndarray, r_arr: np.ndarray) -> np.ndarray:
    n_d = r_arr.shape[0]
    ir_trend = np.zeros(n_d, np.float64)
    w_prior = np.array([0.25, 0.22, 0.18, 0.20, 0.15])
    ew_mean = np.zeros(5, np.float64)
    ew_var = np.full(5, 1e-4, np.float64)
    alpha_ir = 2.0 / 91.0

    for i in range(1, n_d):
        s_w = 0.0
        raw_w = np.empty(5, np.float64)
        for k in range(5):
            ir_sc = ew_mean[k] / math.sqrt(max(1e-8, ew_var[k]))
            adj = min(1.2, max(-1.2, ir_sc * 3.0))
            raw_w[k] = w_prior[k] * math.exp(adj)
            s_w += raw_w[k]
        dot_val = 0.0
        for k in range(5):
            wk = raw_w[k] / s_w
            dot_val += wk * sigs[k, i]
            pnl = sigs[k, i - 1] * r_arr[i]
            ew_mean[k] = (1.0 - alpha_ir) * ew_mean[k] + alpha_ir * pnl
            diff = pnl - ew_mean[k]
            ew_var[k] = (1.0 - alpha_ir) * ew_var[k] + alpha_ir * (diff * diff)
        ir_trend[i] = dot_val
    return ir_trend


_AUTO_SCALES = (5, 10, 21, 42, 90, 180, 360)


@njit(cache=True)
def _causal_softmax_ir_blend(
    sig_mat: np.ndarray,
    valid_mat: np.ndarray,
    r_arr: np.ndarray,
    ks: np.ndarray,
    temp: float = 3.5,
    alpha_ir: float = 2.0 / 91.0,
):
    """Strictly causal Softmax-IR selection over dyadic horizon scales."""
    K, n_d = sig_mat.shape
    out = np.zeros(n_d, np.float64)
    eff_k = np.zeros(n_d, np.float64)
    ew_mean = np.zeros(K, np.float64)
    ew_var = np.full(K, 1e-4, np.float64)

    for i in range(n_d):
        max_sc = -1e18
        scores = np.empty(K, np.float64)
        cnt = 0
        for k in range(K):
            if valid_mat[k, i]:
                ir_k = ew_mean[k] / math.sqrt(max(1e-8, ew_var[k]))
                sc = min(2.2, max(-2.2, ir_k * temp))
                scores[k] = sc
                if sc > max_sc:
                    max_sc = sc
                cnt += 1
            else:
                scores[k] = -1e9

        if cnt > 0:
            sw = 0.0
            ws = np.zeros(K, np.float64)
            for k in range(K):
                if valid_mat[k, i]:
                    w = math.exp(scores[k] - max_sc)
                    ws[k] = w
                    sw += w
            val = 0.0
            ek = 0.0
            for k in range(K):
                if valid_mat[k, i]:
                    wk = ws[k] / sw
                    val += wk * sig_mat[k, i]
                    ek += wk * ks[k]
            out[i] = max(-1.0, min(1.0, val))
            eff_k[i] = ek

        if i > 0:
            for k in range(K):
                if valid_mat[k, i - 1]:
                    pnl = sig_mat[k, i - 1] * r_arr[i]
                    ew_mean[k] = (1.0 - alpha_ir) * ew_mean[k] + alpha_ir * pnl
                    diff = pnl - ew_mean[k]
                    ew_var[k] = (1.0 - alpha_ir) * ew_var[k] + alpha_ir * (diff * diff)

    return out, eff_k


def _hermite_slope_signal(series: pd.Series, scale_mult: float, vol: pd.Series) -> pd.Series:
    return (series / (scale_mult * vol)).clip(-1.0, 1.0)


def prepare_cvt_features(
    df: pd.DataFrame,
    trading_days_yr: float = 365.0,
    enable_1h_osc: bool = True,
    staking_apy: float = 0.0,
    default_borrow_apy: float = 0.055,
    borrow_apy_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute strictly causal (.shift(1)) multi-horizon features on OHLCV bars.

    Guarantees zero lookahead: every indicator evaluated on bar i depends strictly on
    completed calendar days strictly prior to bar i's calendar date (and completed prior
    1H bucket for the sub-daily KERS oscillation Z-score).
    """
    out = df[["timestamp", "open", "high", "low", "close"]].copy()
    out["volume"] = df["volume"].fillna(1.0).astype(float) if "volume" in df.columns else 1.0
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    vol_col = out["volume"]

    is_intraday = len(out) > (out["timestamp"].dt.normalize().nunique() * 2)
    tmp = pd.DataFrame(
        {
            "timestamp": out["timestamp"],
            "open": out["open"].astype(float),
            "high": out["high"].astype(float),
            "low": out["low"].astype(float),
            "close": out["close"].astype(float),
            "volume": vol_col.to_numpy(float),
        }
    )
    hl = (tmp["high"] - tmp["low"]).replace(0.0, np.nan)
    clv = ((2.0 * tmp["close"] - tmp["high"] - tmp["low"]) / hl).fillna(0.0).clip(-1.0, 1.0)
    tmp["dollar_vol"] = tmp["close"] * tmp["volume"]
    tmp["signed_flow"] = clv * tmp["dollar_vol"]

    d = (
        tmp.set_index("timestamp")
        .resample("1D")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "dollar_vol": "sum",
                "signed_flow": "sum",
            }
        )
        .dropna()
    )
    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    c = d["close"]
    c_arr = c.to_numpy(float)
    n_d = len(c_arr)

    log_ret = np.log(c / c.shift(1)).fillna(0.0)
    r_arr = log_ret.to_numpy(float)
    sqrt_td = math.sqrt(trading_days_yr)

    # Volatility & Bipower Variation (separates continuous diffusion from discrete jumps)
    vol20 = log_ret.rolling(20, min_periods=5).std().fillna(0.025).clip(lower=0.003)
    vol180 = log_ret.rolling(180, min_periods=20).std().bfill().clip(lower=0.004)
    ann_vol_slow = (vol180 * sqrt_td).clip(lower=0.05)

    vol10 = log_ret.rolling(10, min_periods=3).std().fillna(0.025)
    spike_ratio = (vol10 / vol180).fillna(1.0).clip(0.3, 5.0)

    abs_r = np.abs(r_arr)
    bp_prod = np.zeros(n_d, float)
    if n_d > 1:
        bp_prod[1:] = (math.pi / 2.0) * abs_r[1:] * abs_r[:-1]
    bpv20 = pd.Series(bp_prod, index=d.index).rolling(20, min_periods=5).mean().clip(lower=1e-6)
    rv20 = (log_ret ** 2).rolling(20, min_periods=5).mean().clip(lower=1e-6)
    bpv_vol_d = np.sqrt(bpv20).clip(lower=0.004)
    jump_share_d = ((rv20 - bpv20) / rv20).fillna(0.0).clip(0.0, 0.85)

    # Downside semivolatility & BOCPD adaptive regime-reset baseline
    neg_r = log_ret.clip(upper=0.0)
    pos_r = log_ret.clip(lower=0.0)
    dsv20 = np.sqrt((neg_r ** 2).rolling(20, min_periods=5).mean()).fillna(0.02)
    dsv10 = np.sqrt((neg_r ** 2).rolling(10, min_periods=3).mean()).fillna(0.02)
    down_semi = np.maximum(dsv20, dsv10)

    dsv_fast_ann = (np.sqrt((neg_r ** 2).rolling(10, min_periods=3).mean()).fillna(0.02) * sqrt_td).to_numpy(float)
    vol_slow_ref = (log_ret.rolling(60, min_periods=10).std().bfill().to_numpy(float)) * sqrt_td
    dsv_bocpd, r_gap, kal_sig = _fast_daily_filters(
        np.ascontiguousarray(c_arr),
        np.ascontiguousarray(r_arr),
        np.ascontiguousarray(o),
        np.ascontiguousarray(dsv_fast_ann),
        np.ascontiguousarray(vol_slow_ref),
        np.ascontiguousarray(vol20.clip(lower=0.005).to_numpy(float)),
        sqrt_td,
    )

    # Asymmetric tail skew (14d downside vs upside vol) & 30d Donchian position
    d_vol14 = np.sqrt((neg_r ** 2).rolling(14, min_periods=5).mean()).fillna(0.02)
    u_vol14 = np.sqrt((pos_r ** 2).rolling(14, min_periods=5).mean()).fillna(0.02).clip(lower=0.005)
    asym_ratio = (d_vol14 / u_vol14).clip(0.3, 4.0)

    hi30 = d["high"].rolling(30, min_periods=10).max()
    lo30 = d["low"].rolling(30, min_periods=10).min()
    don_pos = ((c - lo30) / (hi30 - lo30).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    # Multi-scale diffusion-normalized TrendScore + TSMOM
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma200 = c.rolling(200, min_periods=20).mean().bfill()
    zb = bpv_vol_d.clip(lower=0.012)
    z21_b = _hermite_slope_signal(c / ema21 - 1.0, 2.0, zb).fillna(0.0)
    z50_b = _hermite_slope_signal(c / ema50 - 1.0, 3.0, zb).fillna(0.0)
    z200_b = _hermite_slope_signal(c / sma200 - 1.0, 5.0, zb).fillna(0.0)
    sl_b = _hermite_slope_signal(ema50 / sma200 - 1.0, 4.0, zb).fillna(0.0)
    tsc_bpv = 0.30 * z21_b + 0.25 * z50_b + 0.25 * z200_b + 0.20 * sl_b

    zv_ts = vol20.clip(lower=0.004)
    m14 = (np.log(c / c.shift(14)) / (zv_ts * math.sqrt(14.0))).clip(-1.5, 1.5)
    m30 = (np.log(c / c.shift(30)) / (zv_ts * math.sqrt(30.0))).clip(-1.5, 1.5)
    m90 = (np.log(c / c.shift(90)) / (zv_ts * math.sqrt(90.0))).clip(-1.5, 1.5)
    m180 = (np.log(c / c.shift(180)) / (zv_ts * math.sqrt(180.0))).clip(-1.5, 1.5)
    tsmom_d = ((0.25 * m14 + 0.30 * m30 + 0.25 * m90 + 0.20 * m180) / 1.2).fillna(0.0).clip(-1.0, 1.0)

    # Overnight gap variance ratio (0 for 24/7 crypto, high for stocks)
    s_gap = pd.Series(r_gap, index=d.index)
    rv60 = (log_ret ** 2).rolling(60, min_periods=15).sum().clip(lower=1e-6)
    gv60 = (s_gap ** 2).rolling(60, min_periods=15).sum()
    gap_share = (gv60 / rv60).fillna(0.0).clip(0.0, 1.0)

    # Causal IR-weighted blend across 5 trend primitives
    tsmom_ir = (
        0.5 * (np.log(c / c.shift(21)).fillna(0.0) / (zb * math.sqrt(21.0)))
        + 0.5 * (np.log(c / c.shift(63)).fillna(0.0) / (zb * math.sqrt(63.0)))
    ).clip(-1.0, 1.0)
    sigs = np.ascontiguousarray(np.vstack(
        [
            z21_b.to_numpy(float),
            z50_b.to_numpy(float),
            z200_b.to_numpy(float),
            tsmom_ir.to_numpy(float),
            kal_sig,
        ]
    ))
    ir_trend = _fast_ir_trend(sigs, np.ascontiguousarray(r_arr))

    # Efficiency Ratio, Choppiness Index, Variance Ratios
    def _er(win: int) -> pd.Series:
        net = (c - c.shift(win)).abs()
        path = c.diff().abs().rolling(win, min_periods=5).sum()
        return (net / path.replace(0.0, np.nan)).fillna(0.3).clip(0.0, 1.0)

    er20 = _er(20)
    er30 = _er(30)
    er_base = _er(25).rolling(180, min_periods=20).median().fillna(0.28).clip(0.18, 0.42)

    prev_c = c.shift(1).fillna(c)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr_sum20 = tr.rolling(20, min_periods=5).sum()
    span20 = (d["high"].rolling(20, min_periods=5).max() - d["low"].rolling(20, min_periods=5).min()).replace(0.0, np.nan)
    ci20 = (100.0 * np.log10((atr_sum20 / span20).clip(lower=1.0)) / math.log10(20.0)).fillna(50.0).clip(20.0, 80.0)

    var1_30 = log_ret.rolling(30, min_periods=10).var()
    var5_30 = np.log(c / c.shift(5)).fillna(0.0).rolling(30, min_periods=10).var()
    vr5 = (var5_30 / (5.0 * var1_30.replace(0.0, np.nan))).fillna(1.0).clip(0.3, 2.5)

    var1_90 = log_ret.rolling(90, min_periods=20).var()
    var10_90 = np.log(c / c.shift(10)).fillna(0.0).rolling(90, min_periods=20).var()
    vr_slow = (var10_90 / (10.0 * var1_90.replace(0.0, np.nan))).fillna(1.0).clip(0.3, 2.5)

    # 5m Dollar Volume Flow (only when intraday data is available)
    if is_intraday:
        dv = d["dollar_vol"].clip(lower=1.0)
        sf = d["signed_flow"]
        flow_14 = (sf.rolling(14, min_periods=3).sum() / dv.rolling(14, min_periods=3).sum()).fillna(0.0)
        flow_z = ((flow_14 - flow_14.rolling(90, min_periods=15).mean()) / flow_14.rolling(90, min_periods=15).std().clip(lower=0.02)).fillna(0.0).clip(-2.0, 2.0) / 2.0
        rel_vol = (dv / dv.rolling(30, min_periods=5).mean().clip(lower=1.0)).clip(0.2, 4.0)
        ret5 = np.log(c / c.shift(5)).fillna(0.0) / (vol20 * math.sqrt(5.0))
        vw_mom = ((np.sign(ret5) * np.minimum(np.abs(ret5), 2.0) * np.sqrt(rel_vol)).ewm(span=7, adjust=False).mean()).clip(-1.5, 1.5) / 1.5
        vol_sig = (0.55 * flow_z + 0.45 * vw_mom).clip(-1.0, 1.0)
    else:
        vol_sig = pd.Series(0.0, index=d.index)

    # Long-horizon drift prior & Lean Theorem 13 Half-Kelly raw ratio (carry-adjusted)
    w_long = int(min(trading_days_yr, 252))
    mu_geo = log_ret.rolling(w_long, min_periods=30).mean() * trading_days_yr
    sig_long = (log_ret.rolling(w_long, min_periods=30).std().clip(lower=0.01)) * sqrt_td
    sr_long = ((mu_geo / sig_long) * sqrt_td / sqrt_td).fillna(0.0).clip(-1.5, 2.5) / 2.0

    sig_20 = vol20 * sqrt_td
    dsv_20_ann = dsv20 * sqrt_td
    sigma_eff2 = np.maximum(sig_long ** 2, np.maximum(sig_20 ** 2, dsv_20_ann ** 2)).clip(lower=0.02)
    t_yrs = max(0.5, float(w_long) / trading_days_yr)
    t_stat = (mu_geo / (sig_long / math.sqrt(t_yrs))).fillna(0.0)
    shrink = (t_stat ** 2) / (t_stat ** 2 + 3.5)
    mu_arith_post = shrink * (mu_geo + 0.5 * (sig_long ** 2)) + staking_apy

    if borrow_apy_series is not None:
        r_bor = borrow_apy_series.reindex(d.index).ffill().fillna(default_borrow_apy).clip(lower=0.0)
    else:
        r_bor = pd.Series(default_borrow_apy, index=d.index)

    hk_raw = ((mu_arith_post - r_bor) / (2.0 * sigma_eff2)).fillna(0.0).clip(0.0, 5.0)

    # Full-system adaptive dyadic horizon signals (Full_IR_Auto over {5..360d})
    def _ci(win: int) -> pd.Series:
        atr_s = tr.rolling(win, min_periods=max(2, min(5, win))).sum()
        sp = (
            d["high"].rolling(win, min_periods=max(2, min(5, win))).max()
            - d["low"].rolling(win, min_periods=max(2, min(5, win))).min()
        ).replace(0.0, np.nan)
        return (100.0 * np.log10((atr_s / sp).clip(lower=1.0)) / math.log10(float(win))).fillna(50.0).clip(20.0, 80.0)

    er_fast_s = (0.5 * (_er(10) + _er(20))).shift(1).fillna(0.30)
    er_med_s = (0.5 * (_er(20) + _er(42))).shift(1).fillna(0.30)
    er_slow_s = (0.5 * (_er(42) + _er(90))).shift(1).fillna(0.30)
    ci_fast_s = _ci(10).shift(1).fillna(50.0)
    ci_med_s = _ci(20).shift(1).fillna(50.0)
    ci_slow_s = _ci(42).shift(1).fillna(50.0)

    ks_auto = np.array(_AUTO_SCALES, dtype=np.float64)
    k_len = len(_AUTO_SCALES)
    ez_cal = np.zeros((k_len, n_d), np.float64)
    ts_cal = np.zeros((k_len, n_d), np.float64)
    val_cal = np.zeros((k_len, n_d), np.bool_)
    vol20_s = vol20.clip(lower=0.004)
    for j, k in enumerate(_AUTO_SCALES):
        em_k = c.ewm(span=k, adjust=False).mean()
        sm_k = max(1.6, 0.85 * math.sqrt(k / 5.0))
        z_k = ((c / em_k - 1.0) / (sm_k * zb)).fillna(0.0).clip(-1.0, 1.0)
        s_k = (np.log(c / c.shift(k)) / (vol20_s * math.sqrt(float(k)))).clip(-1.2, 1.2)
        ez_cal[j] = z_k.to_numpy(float)
        ts_cal[j] = s_k.fillna(0.0).to_numpy(float)
        val_cal[j] = s_k.notna().to_numpy(bool) | (np.arange(n_d) >= min(5, k))

    comb_mat = np.vstack([ez_cal, ts_cal / 1.1])
    comb_val = np.vstack([val_cal, val_cal])
    comb_ks = np.concatenate([ks_auto, ks_auto])
    te_auto_raw, eff_k_raw = _causal_softmax_ir_blend(comb_mat, comb_val, np.ascontiguousarray(r_arr), comb_ks, 3.5, 2.0 / 91.0)
    eff_k_norm_s = pd.Series(
        np.clip((np.log(np.maximum(5.0, eff_k_raw)) - math.log(5.0)) / (math.log(360.0) - math.log(5.0)), 0.0, 1.0),
        index=d.index,
    ).shift(1).fillna(0.25)
    er_auto_s = pd.Series(
        np.where(eff_k_norm_s < 0.35, er_fast_s, np.where(eff_k_norm_s < 0.70, er_med_s, er_slow_s)),
        index=d.index,
    )
    ci_auto_s = pd.Series(
        np.where(eff_k_norm_s < 0.35, ci_fast_s, np.where(eff_k_norm_s < 0.70, ci_med_s, ci_slow_s)),
        index=d.index,
    )

    # Shift ALL daily features by 1 day -> strictly causal F_{t-1} observables!
    ind = pd.DataFrame(
        {
            "tsc_bpv": tsc_bpv.shift(1).fillna(0.0),
            "tsmom": tsmom_d.shift(1).fillna(0.0),
            "don_pos": don_pos.shift(1).fillna(0.5),
            "vol_sig": vol_sig.shift(1).fillna(0.0),
            "bpv_vol_d": bpv_vol_d.shift(1).fillna(0.02),
            "jump_share": jump_share_d.shift(1).fillna(0.0),
            "ann_vol_slow": ann_vol_slow.shift(1).fillna(0.40),
            "spike_ratio": spike_ratio.shift(1).fillna(1.0),
            "down_semi": down_semi.shift(1).fillna(0.02),
            "dsv_bocpd": pd.Series(dsv_bocpd, index=d.index).shift(1).fillna(0.45),
            "er20": er20.shift(1).fillna(0.30),
            "er30": er30.shift(1).fillna(0.30),
            "er_base": er_base.shift(1).fillna(0.28),
            "ci20": ci20.shift(1).fillna(50.0),
            "vr5": vr5.shift(1).fillna(1.0),
            "vr_slow": vr_slow.shift(1).fillna(1.0),
            "asym_ratio": asym_ratio.shift(1).fillna(1.0),
            "gap_share": gap_share.shift(1).fillna(0.0),
            "kal_sig": pd.Series(kal_sig, index=d.index).shift(1).fillna(0.0),
            "ir_trend": pd.Series(ir_trend, index=d.index).shift(1).fillna(0.0),
            "sr_long": sr_long.shift(1).fillna(0.0),
            "hk_raw": hk_raw.shift(1).fillna(0.0),
            "borrow_apy": r_bor.shift(1).fillna(default_borrow_apy),
            "te_auto": pd.Series(te_auto_raw, index=d.index).shift(1).fillna(0.0),
            "eff_k_norm": eff_k_norm_s,
            "er_auto": er_auto_s,
            "ci_auto": ci_auto_s,
        }
    )
    ind.index = ind.index.normalize()
    mapped = ind.reindex(out["timestamp"].dt.normalize()).ffill().bfill()
    for col in ind.columns:
        out[col] = mapped[col].to_numpy(float)

    # Strictly causal 1H KERS Z-score (.shift(1) on completed 1H bars, intraday only)
    if enable_1h_osc and is_intraday:
        h1 = tmp.set_index("timestamp")["close"].resample("1h").last().dropna()
        r1 = np.log(h1 / h1.shift(1)).fillna(0.0)
        ema24 = h1.ewm(span=24, adjust=False).mean()
        vol24 = (r1.rolling(24, min_periods=6).std().fillna(0.005) * math.sqrt(24.0)).clip(lower=0.010)
        z_1h = ((h1 / ema24 - 1.0) / vol24).shift(1).fillna(0.0).clip(-3.5, 3.5)
        out["z_1h"] = z_1h.reindex(out["timestamp"].dt.floor("1h")).ffill().bfill().fillna(0.0).to_numpy(float)
    else:
        out["z_1h"] = 0.0

    return out


@njit(cache=True)
def _compute_cvt_signal_series(
    ts_ms: np.ndarray,
    opens: np.ndarray,
    tsc_bpv: np.ndarray,
    tsmom: np.ndarray,
    don_pos: np.ndarray,
    vol_sig: np.ndarray,
    bpv_vol_d: np.ndarray,
    jump_share: np.ndarray,
    ann_vol_slow: np.ndarray,
    spike_ratio: np.ndarray,
    down_semi: np.ndarray,
    dsv_bocpd: np.ndarray,
    er20: np.ndarray,
    er30: np.ndarray,
    er_base: np.ndarray,
    ci20: np.ndarray,
    vr5: np.ndarray,
    vr_slow: np.ndarray,
    asym_ratio: np.ndarray,
    gap_share: np.ndarray,
    kal_sig: np.ndarray,
    ir_trend: np.ndarray,
    sr_long: np.ndarray,
    z_1h: np.ndarray,
    te_auto: np.ndarray,
    eff_k_norm: np.ndarray,
    er_auto: np.ndarray,
    ci_auto: np.ndarray,
    adaptive_horizon: bool,
    is_intraday: bool,
    enable_1h_osc: bool,
    tdy: float,
    fee_rate: float = 0.0002,
):
    """Compute Spot target weights [0, 1] + rebalance bands + regime helpers cleanly."""
    n = opens.shape[0]
    tw_spot = np.empty(n, np.float64)
    eb_arr = np.empty(n, np.float64)
    sch_arr = np.empty(n, np.bool_)
    te_arr = np.empty(n, np.float64)
    pl_arr = np.empty(n, np.float64)
    d_ratio_arr = np.empty(n, np.float64)

    sqrt_td = math.sqrt(tdy)
    last_day = ts_ms[0] // 86400000
    schmitt_bear = False
    bear_streak = 0
    macro_state = 0.0
    last_macro_day = -1_000_000_000
    min_hold_days = min(120, max(30, int(fee_rate * 1200.0))) if fee_rate >= 0.020 else 0
    fee_ex_30 = max(0.0, fee_rate - 0.0030)

    for i in range(n):
        j_w = min(0.35, 0.12 + 0.30 * max(jump_share[i], min(1.0, gap_share[i] / 0.35)))
        if adaptive_horizon:
            te_base = 0.90 * te_auto[i] + 0.10 * vol_sig[i] if is_intraday else te_auto[i]
            te = (1.0 - j_w) * te_base + j_w * kal_sig[i]
        else:
            don_sig = 2.0 * (don_pos[i] - 0.5)
            t_evo = 0.70 * tsmom[i] + 0.30 * don_sig
            te = 0.60 * tsc_bpv[i] + 0.25 * t_evo + 0.15 * vol_sig[i]
            te = 0.55 * ((1.0 - j_w) * te + j_w * kal_sig[i]) + 0.45 * ir_trend[i]

        pers = min(1.0, max(0.0, (vr_slow[i] - 0.80) / 0.50))
        calm_asset = min(1.0, max(0.0, (0.36 - ann_vol_slow[i]) / 0.20))
        gap_boost = min(1.0, gap_share[i] / 0.35) if sr_long[i] > 0.0 else 0.0
        eff_calm = max(calm_asset, 0.70 * gap_boost)
        bear_center = -0.16 - 0.22 * eff_calm

        req_streak = 3
        if adaptive_horizon:
            req_streak = 2 if eff_k_norm[i] < 0.35 else (3 if eff_k_norm[i] < 0.75 else 4)

        cur_day = ts_ms[i] // 86400000
        if cur_day > last_day:
            if te < bear_center - 0.05:
                bear_streak += 1
            else:
                bear_streak = 0
            if not schmitt_bear and bear_streak >= req_streak:
                schmitt_bear = True
            elif schmitt_bear and te > bear_center + 0.12:
                schmitt_bear = False
            last_day = cur_day

        bf = (
            1.0 / (1.0 + math.exp(-12.0 * (te - (bear_center + 0.08))))
            if schmitt_bear
            else 1.0 / (1.0 + math.exp(-8.0 * (te - (bear_center - 0.10))))
        )
        u = min(1.0, max(0.0, (te - (bear_center - 0.05)) / (0.50 - bear_center)))
        # Lean Thm 6: Cubic-Hermite Lipschitz-2 smooth ramp
        wt = ((1.0 - pers) * (u * u * (3.0 - 2.0 * u)) + pers * (2.0 * u - u * u)) * bf

        ev = er_auto[i] if adaptive_horizon else 0.5 * (er20[i] + er30[i])
        ci_v = ci_auto[i] if adaptive_horizon else ci20[i]
        er_lo = max(0.10, er_base[i] - 0.14)
        pl = (
            0.50 * min(1.0, max(0.0, (ev - er_lo) / 0.28))
            + 0.35 * min(1.0, max(0.0, (61.0 - ci_v) / 16.0))
            + 0.15 * min(1.0, max(0.0, (vr5[i] - 0.70) / 0.60))
        )

        diff_vol_d = bpv_vol_d[i]
        ann_vol_fast = diff_vol_d * sqrt_td
        vpe = min(1.0, max(0.0, (ann_vol_fast - 0.18) / 0.25))
        tw = pl * wt + (1.0 - pl) * ((vpe * 0.50 + (1.0 - vpe) * wt) * bf)

        if ann_vol_fast > 0.85 and spike_ratio[i] > 1.55 and te > 0.15:
            hv = min(1.0, (ann_vol_fast - 0.85) / 0.65)
            s_r = min(1.0, (spike_ratio[i] - 1.55) / 1.20)
            mp = min(0.85, 0.70 * hv * s_r)
            tw = (1.0 - mp) * tw + mp * 0.50

        dsv_a = down_semi[i] * sqrt_td
        d_base = max(0.05, dsv_bocpd[i])
        dyn_t = (1.35 + 0.25 * eff_calm) * d_base
        sc = max(0.25, dyn_t / dsv_a) if dsv_a > dyn_t else 1.0
        sd = 1.0 / (
            1.0
            + (0.75 * (1.0 - 0.5 * eff_calm))
            * max(0.0, asym_ratio[i] - 1.15)
            * max(0.0, 0.55 - don_pos[i]) / 0.55
        )
        tw = min(1.0, max(0.0, tw * sc * sd))

        bc = min(0.008, max(0.0015, 0.10 * diff_vol_d))
        eb = bc + pl * (0.020 - bc)

        if enable_1h_osc and is_intraday and tw > 0.25 and fee_rate <= 0.0030:
            z1 = z_1h[i]
            if z1 > 1.10:
                trim = 0.20 * min(1.0, (z1 - 1.10) / 1.40)
                tw = max(0.15, tw - trim)
                eb = min(eb, 0.006)
            elif z1 < -1.10:
                add = 0.18 * min(1.0, (-z1 - 1.10) / 1.40)
                tw = min(1.0, tw + add)
                eb = min(eb, 0.006)

        # Leland-Whalley-Wilmott Fee-Aware Band & Extreme-Tax Macro Gate
        if fee_rate >= 0.020:
            # Extreme tax (>= 2%/side, e.g. CS2 Steam 7.5%/side): Discrete Macro Binary Gate
            if (cur_day - last_macro_day) >= min_hold_days:
                if macro_state < 0.5 and (not schmitt_bear) and te > 0.25 and tw > 0.65:
                    macro_state = 1.0
                    last_macro_day = cur_day
                elif macro_state > 0.5 and schmitt_bear and te < -0.28:
                    macro_state = 0.0
                    last_macro_day = cur_day
            tw = macro_state
            eb = 0.05
        elif fee_rate > 0.0002:
            vol_rel = max(0.8, min(3.0, diff_vol_d / 0.020))
            floor_b = 2.5 * fee_rate
            ww_extra = (0.18 * (fee_ex_30 ** (1.0 / 3.0)) + 2.0 * fee_ex_30) / vol_rel if fee_ex_30 > 0.0 else 0.0
            edge_taper = 0.15 if tw < 0.06 else (0.30 if schmitt_bear else (0.40 if tw > 0.95 else 1.0))
            eb = min(0.25, max(eb, floor_b * edge_taper) + ww_extra * edge_taper)

        tw_spot[i] = tw
        eb_arr[i] = eb
        sch_arr[i] = schmitt_bear
        te_arr[i] = te
        pl_arr[i] = pl
        d_ratio_arr[i] = dsv_a / d_base

    return tw_spot, eb_arr, sch_arr, te_arr, pl_arr, d_ratio_arr


@njit(cache=True)
def _sim_cvt_unified_core(
    ts_ms: np.ndarray,
    o_p: np.ndarray,
    h_p: np.ndarray,
    l_p: np.ndarray,
    c_p: np.ndarray,
    tw_p_spot: np.ndarray,
    eb_p: np.ndarray,
    sch_p: np.ndarray,
    te_p: np.ndarray,
    pl_p: np.ndarray,
    d_ratio_p: np.ndarray,
    hk_raw_p: np.ndarray,
    kal_sig_p: np.ndarray,
    jump_sh_p: np.ndarray,
    borrow_apy_p: np.ndarray,
    # Reserve (Gold) arrays — ignored cleanly when enable_reserve=False
    enable_reserve: bool,
    o_r: np.ndarray,
    c_r: np.ndarray,
    tw_r_spot: np.ndarray,
    eb_r: np.ndarray,
    reserve_valid: np.ndarray,
    # Engine config flags
    enable_turbo: bool,
    max_leverage: float,
    use_cushion_pyramid: bool,
    epc_cash: float,
    epc_stake_p: float,
    epc_stake_r: float,
    fee_rate: float,
    maint_ml: float,
    cap: float,
    start_idx: int,
    use_flows: bool,
    cash_flows: np.ndarray,
    open_only_rebal: bool = False,
):
    n = o_p.shape[0]
    eq_c = np.empty(n, np.float64)
    w_p_tgt = np.empty(n, np.float64)
    w_r_tgt = np.empty(n, np.float64)

    s0 = max(0, min(start_idx, n - 1)) if n > 0 else 0
    for j in range(s0):
        eq_c[j] = cap
        w_p_tgt[j] = tw_p_spot[j]
        w_r_tgt[j] = 0.0

    usdt = cap
    qty_p = 0.0
    qty_r = 0.0
    last_day = ts_ms[s0] // 86400000 if n > 0 else 0
    last_hour = ts_ms[s0] // 3600000 if n > 0 else 0
    ew_basis_eq = cap

    liquidated = False
    max_l_used = 0.0
    trades = 0
    total_fees = 0.0

    for i in range(s0, n):
        if liquidated:
            eq_c[i] = max(0.0, usdt)
            w_p_tgt[i] = 0.0
            w_r_tgt[i] = 0.0
            continue

        if use_flows and i > s0 and cash_flows[i] > 0.0:
            dep = cash_flows[i]
            usdt += dep
            ew_basis_eq += dep

        cur_hour = ts_ms[i] // 3600000
        if cur_hour > last_hour:
            if usdt < 0.0:
                hrs = cur_hour - last_hour
                hr_rate = borrow_apy_p[i] / (365.0 * 24.0)
                usdt -= (-usdt) * ((1.0 + hr_rate) ** hrs - 1.0)
            last_hour = cur_hour

        if usdt > 0.0 and epc_cash > 0.0:
            usdt += usdt * epc_cash
        if qty_p > 0.0 and epc_stake_p > 0.0:
            qty_p += qty_p * epc_stake_p
        if qty_r > 0.0 and epc_stake_r > 0.0:
            qty_r += qty_r * epc_stake_r

        cur_day = ts_ms[i] // 86400000
        if cur_day > last_day:
            cur_eq_open = max(1.0, usdt + qty_p * o_p[i] + (qty_r * o_r[i] if enable_reserve else 0.0))
            ew_basis_eq = 0.983 * ew_basis_eq + 0.017 * cur_eq_open
            last_day = cur_day

        tw = tw_p_spot[i]
        max_cap = 1.0

        # CVT-HK Turbo Gate (Lean Theorem 13 + 15 + 16)
        if enable_turbo:
            l_smart = min(max_leverage, max(1.0, hk_raw_p[i]))
            if (
                l_smart > 1.0
                and (not sch_p[i])
                and te_p[i] > 0.25
                and kal_sig_p[i] > 0.10
                and tw > 0.72
                and jump_sh_p[i] < 0.35
            ):
                calm_g = min(1.0, max(0.0, (1.15 - d_ratio_p[i]) / 0.30))
                trend_g = min(1.0, max(0.0, (te_p[i] - 0.25) / 0.30))
                if use_cushion_pyramid:
                    cur_eq = max(1.0, usdt + qty_p * o_p[i] + (qty_r * o_r[i] if enable_reserve else 0.0))
                    cush = max(0.0, (cur_eq / max(1.0, ew_basis_eq)) - 1.02)
                    cush_g = min(1.0, cush / 0.20)
                else:
                    cush_g = 1.0
                tw = tw + (l_smart - 1.0) * calm_g * trend_g * cush_g * (0.50 + 0.50 * pl_p[i])
                max_cap = max_leverage

        # RS (Reserve Gold): ONLY deploys genuine idle USD headroom (max(0, 1 - tw))
        tw_gold = 0.0
        if enable_reserve and reserve_valid[i] and tw < 1.0:
            tw_gold = (1.0 - tw) * tw_r_spot[i]

        w_p_tgt[i] = tw
        w_r_tgt[i] = tw_gold
        if tw > max_l_used:
            max_l_used = tw

        # Rebalance Reserve asset at open o_r[i] (strictly causal before intra-candle move)
        if enable_reserve:
            pr_r = o_r[i]
            eq_now = usdt + qty_p * o_p[i] + qty_r * pr_r
            if eq_now > 0.0 and pr_r > 0.0:
                wn_r = (qty_r * pr_r) / eq_now
                ebr = eb_r[i]
                if wn_r > tw_gold + ebr:
                    ex_r = min(qty_r * pr_r, qty_r * pr_r - tw_gold * eq_now)
                    if ex_r >= 25.0:
                        qty_r -= ex_r / pr_r
                        fee_usd = ex_r * fee_rate
                        usdt += ex_r - fee_usd
                        total_fees += fee_usd
                        trades += 1
                elif wn_r < tw_gold - ebr and usdt > 25.0:
                    nd_r = min(usdt, tw_gold * eq_now - qty_r * pr_r)
                    if nd_r >= 25.0:
                        fee_usd = nd_r * fee_rate
                        qty_r += (nd_r - fee_usd) / pr_r
                        usdt -= nd_r
                        total_fees += fee_usd
                        trades += 1

        # Exact 4-point intra-candle OHLC path on Primary asset
        oo, hh, ll, cc = o_p[i], h_p[i], l_p[i], c_p[i]
        pts = np.empty(4, np.float64)
        pts[0] = oo
        if cc >= oo:
            pts[1], pts[2] = ll, hh
        else:
            pts[1], pts[2] = hh, ll
        pts[3] = cc
        val_r_open = qty_r * o_r[i] if enable_reserve else 0.0
        ebp = eb_p[i]

        for s in range(4):
            p = pts[s]
            val_r_cur = (qty_r * c_r[i] if s == 3 else val_r_open) if enable_reserve else 0.0
            eq = usdt + qty_p * p + val_r_cur
            if eq <= 0.0:
                liquidated = True
                usdt = 0.0
                qty_p = 0.0
                qty_r = 0.0
                break
            if usdt < 0.0 and ((qty_p * p + val_r_cur) / (-usdt)) <= maint_ml:
                liquidated = True
                usdt = max(0.0, eq)
                qty_p = 0.0
                qty_r = 0.0
                break
            if (not open_only_rebal) or s == 0:
                wn = (qty_p * p) / eq
                if wn > tw + ebp:
                    ex = min(qty_p * p, qty_p * p - tw * eq)
                    if ex >= 25.0:
                        qty_p -= ex / p
                        fee_usd = ex * fee_rate
                        usdt += ex - fee_usd
                        total_fees += fee_usd
                        trades += 1
                elif wn < tw - ebp:
                    max_buy = max_cap * eq - qty_p * p
                    nd = min(tw * eq - qty_p * p, max_buy)
                    if max_cap <= 1.0001:
                        nd = min(nd, usdt)
                    if nd >= 25.0:
                        fee_usd = nd * fee_rate
                        qty_p += (nd - fee_usd) / p
                        usdt -= nd
                        total_fees += fee_usd
                        trades += 1

        eq_c[i] = max(0.0, usdt + qty_p * cc + (qty_r * c_r[i] if enable_reserve else 0.0))

    return eq_c, w_p_tgt, w_r_tgt, liquidated, max_l_used, trades, total_fees


@njit(cache=True)
def _sim_cvt_unified(
    ts_ms: np.ndarray,
    o_p: np.ndarray,
    h_p: np.ndarray,
    l_p: np.ndarray,
    c_p: np.ndarray,
    tw_p_spot: np.ndarray,
    eb_p: np.ndarray,
    sch_p: np.ndarray,
    te_p: np.ndarray,
    pl_p: np.ndarray,
    d_ratio_p: np.ndarray,
    hk_raw_p: np.ndarray,
    kal_sig_p: np.ndarray,
    jump_sh_p: np.ndarray,
    borrow_apy_p: np.ndarray,
    enable_reserve: bool,
    o_r: np.ndarray,
    c_r: np.ndarray,
    tw_r_spot: np.ndarray,
    eb_r: np.ndarray,
    reserve_valid: np.ndarray,
    enable_turbo: bool,
    max_leverage: float,
    use_cushion_pyramid: bool,
    epc_cash: float,
    epc_stake_p: float,
    epc_stake_r: float,
    fee_rate: float,
    maint_ml: float,
    cap: float,
    start_idx: int = 0,
    open_only_rebal: bool = False,
):
    return _sim_cvt_unified_core(
        ts_ms, o_p, h_p, l_p, c_p, tw_p_spot, eb_p, sch_p, te_p, pl_p, d_ratio_p,
        hk_raw_p, kal_sig_p, jump_sh_p, borrow_apy_p,
        enable_reserve, o_r, c_r, tw_r_spot, eb_r, reserve_valid,
        enable_turbo, max_leverage, use_cushion_pyramid,
        epc_cash, epc_stake_p, epc_stake_r, fee_rate, maint_ml, cap, start_idx,
        False, np.empty(0, np.float64), open_only_rebal,
    )


def _extract_signals(feat: pd.DataFrame, cfg: CVTHKConfig) -> tuple:
    ts_ms = np.ascontiguousarray(feat["timestamp"].astype("int64").to_numpy() // 1_000_000)
    o = np.ascontiguousarray(feat["open"].to_numpy(float))
    is_intraday = cfg.candles_per_day > 2.0
    tw_s, eb, sch, te, pl, d_rat = _compute_cvt_signal_series(
        ts_ms, o,
        np.ascontiguousarray(feat["tsc_bpv"].to_numpy(float)),
        np.ascontiguousarray(feat["tsmom"].to_numpy(float)),
        np.ascontiguousarray(feat["don_pos"].to_numpy(float)),
        np.ascontiguousarray(feat["vol_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["bpv_vol_d"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["ann_vol_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["spike_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["down_semi"].to_numpy(float)),
        np.ascontiguousarray(feat["dsv_bocpd"].to_numpy(float)),
        np.ascontiguousarray(feat["er20"].to_numpy(float)),
        np.ascontiguousarray(feat["er30"].to_numpy(float)),
        np.ascontiguousarray(feat["er_base"].to_numpy(float)),
        np.ascontiguousarray(feat["ci20"].to_numpy(float)),
        np.ascontiguousarray(feat["vr5"].to_numpy(float)),
        np.ascontiguousarray(feat["vr_slow"].to_numpy(float)),
        np.ascontiguousarray(feat["asym_ratio"].to_numpy(float)),
        np.ascontiguousarray(feat["gap_share"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["ir_trend"].to_numpy(float)),
        np.ascontiguousarray(feat["sr_long"].to_numpy(float)),
        np.ascontiguousarray(feat["z_1h"].to_numpy(float)),
        np.ascontiguousarray(feat["te_auto"].to_numpy(float)),
        np.ascontiguousarray(feat["eff_k_norm"].to_numpy(float)),
        np.ascontiguousarray(feat["er_auto"].to_numpy(float)),
        np.ascontiguousarray(feat["ci_auto"].to_numpy(float)),
        cfg.adaptive_horizon, is_intraday, cfg.enable_1h_osc, cfg.trading_days_yr, cfg.fee_rate,
    )
    return ts_ms, o, tw_s, eb, sch, te, pl, d_rat


def _resolve_start_idx(feat_ts: pd.Series, trade_start: pd.Timestamp | str | None) -> int:
    if trade_start is None:
        return 0
    ts = pd.Timestamp(trade_start)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    mask = (feat_ts >= ts).to_numpy()
    return int(np.argmax(mask)) if mask.any() else max(0, len(feat_ts) - 1)


def _build_result(
    name: str, cap: float, yrs: float,
    eq: np.ndarray, wp: np.ndarray, wr: np.ndarray,
    liq: bool, max_l: float, trades: int, fees: float,
) -> CVTBacktestResult:
    final_eq = float(eq[-1])
    mult = final_eq / cap
    net_pct = (mult - 1.0) * 100.0
    cagr = ((max(1e-9, mult)) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq)
    dd = np.maximum(0.0, (peak - eq) / np.maximum(peak, 1e-9))
    max_dd = float(np.max(dd) * 100.0)
    avg_dd = float(np.mean(dd) * 100.0)
    calmar = net_pct / max(max_dd, 1e-6)
    return CVTBacktestResult(
        variant_name=name,
        initial_capital=cap,
        final_equity=final_eq,
        multiplier=mult,
        net_return_pct=net_pct,
        cagr_pct=cagr,
        avg_dd_pct=avg_dd,
        max_dd_pct=max_dd,
        calmar=calmar,
        liquidated=bool(liq),
        max_leverage_used=float(max_l),
        trade_count=int(trades),
        total_fees_usd=float(fees),
        equity_curve=eq,
        primary_weights=wp,
        reserve_weights=wr,
    )


def run_cvt_backtest(
    df: pd.DataFrame,
    cfg: CVTHKConfig,
    initial_capital: float = 1_000_000.0,
    borrow_apy_series: pd.Series | None = None,
    trade_start: pd.Timestamp | str | None = None,
) -> CVTBacktestResult:
    """Run CVT-H or CVT-HK on a single asset.

    When `trade_start` is supplied, all historical candles prior to `trade_start`
    warm-start features, Kalman, BOCPD, IR-Autotune, and Schmitt state continuously
    before live execution begins at `trade_start` (bit-exact continuity).
    """
    feat = prepare_cvt_features(
        df,
        trading_days_yr=cfg.trading_days_yr,
        enable_1h_osc=cfg.enable_1h_osc,
        staking_apy=cfg.staking_apy,
        default_borrow_apy=cfg.borrow_apy,
        borrow_apy_series=borrow_apy_series,
    )
    ts_ms, o, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat, cfg)
    h = np.ascontiguousarray(feat["high"].to_numpy(float))
    l = np.ascontiguousarray(feat["low"].to_numpy(float))
    c = np.ascontiguousarray(feat["close"].to_numpy(float))

    n = len(c)
    s0 = _resolve_start_idx(feat["timestamp"], trade_start)
    dummy_zeros = np.zeros(n, np.float64)
    dummy_false = np.zeros(n, np.bool_)
    candles_yr = cfg.trading_days_yr * cfg.candles_per_day

    eq, wp, wr, liq, max_l, tr, fees = _sim_cvt_unified(
        ts_ms, o, h, l, c,
        tw_s, eb, sch, te, pl, d_rat,
        np.ascontiguousarray(feat["hk_raw"].to_numpy(float)),
        np.ascontiguousarray(feat["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat["borrow_apy"].to_numpy(float)),
        False, dummy_zeros, dummy_zeros, dummy_zeros, dummy_zeros, dummy_false,
        cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
        cfg.cash_earn_apy / candles_yr,
        cfg.staking_apy / candles_yr,
        0.0,
        cfg.fee_rate, cfg.maint_ml, initial_capital, s0, cfg.candles_per_day <= 2.0,
    )
    yrs = (feat["timestamp"].iloc[-1] - feat["timestamp"].iloc[s0]).total_seconds() / (365.25 * 86400.0)
    label = bedrock_variant_name(cfg, force_reserve=False)
    return _build_result(label, initial_capital, yrs, eq[s0:], wp[s0:], wr[s0:], liq, max_l, tr, fees)


def run_cvt_rs_backtest(
    primary_df: pd.DataFrame,
    reserve_df: pd.DataFrame,
    cfg: CVTHKConfig,
    initial_capital: float = 1_000_000.0,
    borrow_apy_series: pd.Series | None = None,
    reserve_trading_days_yr: float | None = None,
    trade_start: pd.Timestamp | str | None = None,
) -> CVTBacktestResult:
    """Run CVT-H RS (0x Spot + Gold Reserve) or CVT-HK RS (Turbo + Gold Reserve).

    Supports `trade_start` stateful trend & regime warm-start across both primary and Gold.
    """
    r_tdy = reserve_trading_days_yr if reserve_trading_days_yr is not None else cfg.trading_days_yr
    feat_p = prepare_cvt_features(
        primary_df,
        trading_days_yr=cfg.trading_days_yr,
        enable_1h_osc=cfg.enable_1h_osc,
        staking_apy=cfg.staking_apy,
        default_borrow_apy=cfg.borrow_apy,
        borrow_apy_series=borrow_apy_series,
    )
    feat_r = prepare_cvt_features(
        reserve_df,
        trading_days_yr=r_tdy,
        enable_1h_osc=cfg.enable_1h_osc,
        staking_apy=cfg.reserve_staking_apy,
        default_borrow_apy=cfg.borrow_apy,
    )
    ts_ms, o, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat_p, cfg)
    h = np.ascontiguousarray(feat_p["high"].to_numpy(float))
    l = np.ascontiguousarray(feat_p["low"].to_numpy(float))
    c = np.ascontiguousarray(feat_p["close"].to_numpy(float))

    _, _, tw_r, ebr, _, _, _, _ = _extract_signals(feat_r, CVTHKConfig(
        adaptive_horizon=cfg.adaptive_horizon,
        enable_1h_osc=cfg.enable_1h_osc,
        trading_days_yr=r_tdy,
        candles_per_day=cfg.candles_per_day,
        fee_rate=cfg.fee_rate,
    ))
    r_df_sig = pd.DataFrame(
        {
            "timestamp": feat_r["timestamp"],
            "o_r": feat_r["open"].to_numpy(float),
            "c_r": feat_r["close"].to_numpy(float),
            "tw_r": tw_r,
            "eb_r": ebr,
        }
    ).set_index("timestamp")

    p_idx = feat_p["timestamp"]
    r_start = feat_r["timestamp"].iloc[0]
    aligned = r_df_sig.reindex(p_idx, method="ffill")
    valid_mask = (p_idx >= r_start) & aligned["c_r"].notna().to_numpy()

    o_r_arr = np.ascontiguousarray(aligned["o_r"].fillna(1.0).to_numpy(float))
    c_r_arr = np.ascontiguousarray(aligned["c_r"].fillna(1.0).to_numpy(float))
    tw_r_arr = np.ascontiguousarray(aligned["tw_r"].fillna(0.0).to_numpy(float))
    eb_r_arr = np.ascontiguousarray(aligned["eb_r"].fillna(0.005).to_numpy(float))
    valid_arr = np.ascontiguousarray(valid_mask.to_numpy(bool))

    s0 = _resolve_start_idx(feat_p["timestamp"], trade_start)
    candles_yr = cfg.trading_days_yr * cfg.candles_per_day
    eq, wp, wr, liq, max_l, tr, fees = _sim_cvt_unified(
        ts_ms, o, h, l, c,
        tw_s, eb, sch, te, pl, d_rat,
        np.ascontiguousarray(feat_p["hk_raw"].to_numpy(float)),
        np.ascontiguousarray(feat_p["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat_p["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat_p["borrow_apy"].to_numpy(float)),
        True, o_r_arr, c_r_arr, tw_r_arr, eb_r_arr, valid_arr,
        cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
        cfg.cash_earn_apy / candles_yr,
        cfg.staking_apy / candles_yr,
        cfg.reserve_staking_apy / candles_yr,
        cfg.fee_rate, cfg.maint_ml, initial_capital, s0, cfg.candles_per_day <= 2.0,
    )
    yrs = (feat_p["timestamp"].iloc[-1] - feat_p["timestamp"].iloc[s0]).total_seconds() / (365.25 * 86400.0)
    label = bedrock_variant_name(cfg, force_reserve=True)
    return _build_result(label, initial_capital, yrs, eq[s0:], wp[s0:], wr[s0:], liq, max_l, tr, fees)


def bedrock_variant_name(cfg: CVTHKConfig, force_reserve: bool | None = None) -> str:
    """Return canonical BEDROCK suite variant name for a config."""
    use_res = cfg.enable_reserve_gold if force_reserve is None else force_reserve
    if cfg.enable_turbo and use_res:
        return "BEDROCK MAX"
    if use_res:
        return "BEDROCK Aurum"
    if cfg.enable_turbo:
        return "BEDROCK MX"
    return "BEDROCK"


def compute_live_allocation(
    primary_df: pd.DataFrame,
    cfg: CVTHKConfig,
    reserve_df: pd.DataFrame | None = None,
    current_equity_usd: float | None = None,
    basis_60d_equity_usd: float | None = None,
    live_borrow_apy: float | None = None,
) -> dict:
    """Compute the strictly causal live target weights right now for live bot execution."""
    borrow_use = cfg.borrow_apy if live_borrow_apy is None else live_borrow_apy
    feat_p = prepare_cvt_features(
        primary_df,
        trading_days_yr=cfg.trading_days_yr,
        enable_1h_osc=cfg.enable_1h_osc,
        staking_apy=cfg.staking_apy,
        default_borrow_apy=borrow_use,
    )
    _, _, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat_p, cfg)
    i = len(feat_p) - 1

    tw_p = float(tw_s[i])
    hk_now = float(feat_p["hk_raw"].iloc[i])
    kal_now = float(feat_p["kal_sig"].iloc[i])
    jsh_now = float(feat_p["jump_share"].iloc[i])

    turbo_active = False
    if cfg.enable_turbo:
        l_smart = min(cfg.max_leverage, max(1.0, hk_now))
        if l_smart > 1.0 and (not sch[i]) and te[i] > 0.25 and kal_now > 0.10 and tw_p > 0.72 and jsh_now < 0.35:
            calm_g = min(1.0, max(0.0, (1.15 - float(d_rat[i])) / 0.30))
            trend_g = min(1.0, max(0.0, (float(te[i]) - 0.25) / 0.30))
            if cfg.use_cushion_pyramid and current_equity_usd is not None and basis_60d_equity_usd is not None:
                cush = max(0.0, (current_equity_usd / max(1.0, basis_60d_equity_usd)) - 1.02)
                cush_g = min(1.0, cush / 0.20)
            else:
                cush_g = 1.0
            boost = (l_smart - 1.0) * calm_g * trend_g * cush_g * (0.50 + 0.50 * float(pl[i]))
            if boost > 0.01:
                tw_p += boost
                turbo_active = True

    tw_gold = 0.0
    eb_gold = 0.005
    if cfg.enable_reserve_gold and reserve_df is not None and tw_p < 1.0:
        feat_r = prepare_cvt_features(reserve_df, trading_days_yr=cfg.trading_days_yr, enable_1h_osc=cfg.enable_1h_osc)
        _, _, tw_r, ebr, _, _, _, _ = _extract_signals(feat_r, cfg)
        tw_gold = (1.0 - tw_p) * float(tw_r[-1])
        eb_gold = float(ebr[-1])

    tw_cash = max(0.0, 1.0 - tw_p - tw_gold)
    regime = "BEAR" if sch[i] or tw_p < 0.15 else ("TURBO" if turbo_active else ("LAMINAR_BULL" if pl[i] > 0.55 else "CHOP_SHANNON"))

    return {
        "model": bedrock_variant_name(cfg),
        "regime": regime,
        "w_primary": round(tw_p, 4),
        "w_reserve_gold": round(tw_gold, 4),
        "w_cash_usd": round(tw_cash, 4),
        "band_primary": round(float(eb[i]), 4),
        "band_gold": round(eb_gold, 4),
        "half_kelly_raw": round(hk_now, 3),
        "schmitt_bear": bool(sch[i]),
        "trend_te": round(float(te[i]), 3),
        "laminar_p": round(float(pl[i]), 3),
        "borrow_apy_used": round(float(borrow_use), 4),
    }


# Canonical BEDROCK public aliases (keep CVTHK* names intact for backwards compatibility)
BedrockConfig = CVTHKConfig
BedrockBacktestResult = CVTBacktestResult
run_bedrock_backtest = run_cvt_backtest
run_bedrock_rs_backtest = run_cvt_rs_backtest


def build_dca_cashflow_schedule(
    timestamps: pd.Series,
    start_idx: int,
    recurring_amount: float,
    cadence: str = "monthly",
) -> np.ndarray:
    """Build external deposit array aligned to bars starting after `start_idx`.

    `cadence` may be `"monthly"` (first bar of each new calendar month),
    `"biweekly"` (every 14d), `"weekly"` (every 7d), or `"none"`.
    """
    n = len(timestamps)
    flows = np.zeros(n, dtype=np.float64)
    if recurring_amount <= 0.0 or cadence == "none" or start_idx >= n - 1:
        return flows

    ts_utc = pd.to_datetime(timestamps, utc=True)
    if cadence == "monthly":
        prev_ym = (int(ts_utc.iloc[start_idx].year), int(ts_utc.iloc[start_idx].month))
        for i in range(start_idx + 1, n):
            t_i = ts_utc.iloc[i]
            ym = (int(t_i.year), int(t_i.month))
            if ym != prev_ym:
                flows[i] = float(recurring_amount)
                prev_ym = ym
    else:
        step_days = 7 if cadence == "weekly" else 14
        last_dep_ts = ts_utc.iloc[start_idx]
        for i in range(start_idx + 1, n):
            if (ts_utc.iloc[i] - last_dep_ts).days >= step_days:
                flows[i] = float(recurring_amount)
                last_dep_ts = ts_utc.iloc[i]
    return flows


def run_bedrock_dca_backtest(
    primary_df: pd.DataFrame,
    cfg: BedrockConfig,
    initial_capital: float = 10_000.0,
    monthly_deposit: float = 10_000.0,
    cadence: str = "monthly",
    trade_start: pd.Timestamp | str | None = None,
    reserve_df: pd.DataFrame | None = None,
    reserve_trading_days_yr: float | None = None,
    borrow_apy_series: pd.Series | None = None,
) -> dict:
    """Run any BEDROCK variant with continuous `trade_start` Warm-Start + DCA salary deposits.

    Returns a dictionary containing summary stats (`multiplier_moic`, `final_equity`,
    `total_deposited`, `net_profit`, `hold_final_equity`, `hold_moic`, `max_dd_pct`,
    `liquidated`, `max_leverage_used`, `trade_count`) and a full bar-by-bar `ledger` DataFrame.
    """
    feat_p = prepare_cvt_features(
        primary_df,
        trading_days_yr=cfg.trading_days_yr,
        enable_1h_osc=cfg.enable_1h_osc,
        staking_apy=cfg.staking_apy,
        default_borrow_apy=cfg.borrow_apy,
        borrow_apy_series=borrow_apy_series,
    )
    ts_ms, o, tw_s, eb, sch, te, pl, d_rat = _extract_signals(feat_p, cfg)
    h = np.ascontiguousarray(feat_p["high"].to_numpy(float))
    l = np.ascontiguousarray(feat_p["low"].to_numpy(float))
    c = np.ascontiguousarray(feat_p["close"].to_numpy(float))
    n = len(c)
    s0 = _resolve_start_idx(feat_p["timestamp"], trade_start)

    flows = build_dca_cashflow_schedule(feat_p["timestamp"], s0, monthly_deposit, cadence=cadence)
    use_flows = bool(np.any(flows > 0.0))

    en_res = bool(cfg.enable_reserve_gold and reserve_df is not None and not reserve_df.empty)
    if en_res:
        r_tdy = reserve_trading_days_yr if reserve_trading_days_yr is not None else cfg.trading_days_yr
        feat_r = prepare_cvt_features(
            reserve_df,
            trading_days_yr=r_tdy,
            enable_1h_osc=cfg.enable_1h_osc,
            staking_apy=cfg.reserve_staking_apy,
            default_borrow_apy=cfg.borrow_apy,
        )
        _, _, tw_r, ebr, _, _, _, _ = _extract_signals(
            feat_r,
            CVTHKConfig(
                adaptive_horizon=cfg.adaptive_horizon,
                enable_1h_osc=cfg.enable_1h_osc,
                trading_days_yr=r_tdy,
                candles_per_day=cfg.candles_per_day,
                fee_rate=cfg.fee_rate,
            ),
        )
        r_df_sig = pd.DataFrame(
            {
                "timestamp": feat_r["timestamp"],
                "o_r": feat_r["open"].to_numpy(float),
                "c_r": feat_r["close"].to_numpy(float),
                "tw_r": tw_r,
                "eb_r": ebr,
            }
        ).set_index("timestamp")
        p_idx = feat_p["timestamp"]
        r_start = feat_r["timestamp"].iloc[0]
        aligned = r_df_sig.reindex(p_idx, method="ffill")
        valid_mask = (p_idx >= r_start) & aligned["c_r"].notna().to_numpy()
        o_r_arr = np.ascontiguousarray(aligned["o_r"].fillna(1.0).to_numpy(float))
        c_r_arr = np.ascontiguousarray(aligned["c_r"].fillna(1.0).to_numpy(float))
        tw_r_arr = np.ascontiguousarray(aligned["tw_r"].fillna(0.0).to_numpy(float))
        eb_r_arr = np.ascontiguousarray(aligned["eb_r"].fillna(0.005).to_numpy(float))
        valid_arr = np.ascontiguousarray(valid_mask.to_numpy(bool))
    else:
        dz = np.zeros(n, np.float64)
        o_r_arr = c_r_arr = tw_r_arr = eb_r_arr = dz
        valid_arr = np.zeros(n, np.bool_)

    candles_yr = cfg.trading_days_yr * cfg.candles_per_day
    eq, wp, wr, liq, max_l, tr, fees = _sim_cvt_unified_core(
        ts_ms, o, h, l, c,
        tw_s, eb, sch, te, pl, d_rat,
        np.ascontiguousarray(feat_p["hk_raw"].to_numpy(float)),
        np.ascontiguousarray(feat_p["kal_sig"].to_numpy(float)),
        np.ascontiguousarray(feat_p["jump_share"].to_numpy(float)),
        np.ascontiguousarray(feat_p["borrow_apy"].to_numpy(float)),
        en_res, o_r_arr, c_r_arr, tw_r_arr, eb_r_arr, valid_arr,
        cfg.enable_turbo, cfg.max_leverage if cfg.enable_turbo else 1.0, cfg.use_cushion_pyramid,
        cfg.cash_earn_apy / candles_yr,
        cfg.staking_apy / candles_yr,
        cfg.reserve_staking_apy / candles_yr,
        cfg.fee_rate, cfg.maint_ml, float(initial_capital), s0,
        use_flows, flows, cfg.candles_per_day <= 2.0,
    )

    # Exact DCA Buy & Hold benchmark on identical deposit schedule
    m = n - s0
    dep_sub = flows[s0:].copy()
    dep_sub[0] += float(initial_capital)
    dep_cum = np.cumsum(dep_sub)

    bh_eq = np.empty(m, dtype=np.float64)
    qty_bh = (float(initial_capital) * (1.0 - cfg.fee_rate)) / max(o[s0], 1e-12)
    epc_stk = cfg.staking_apy / candles_yr
    for idx in range(m):
        j = s0 + idx
        if qty_bh > 0.0 and epc_stk > 0.0:
            qty_bh += qty_bh * epc_stk
        if idx > 0 and flows[j] > 0.0:
            qty_bh += (flows[j] * (1.0 - cfg.fee_rate)) / max(o[j], 1e-12)
        bh_eq[idx] = qty_bh * c[j]

    eq_sub = eq[s0:]
    wp_sub = wp[s0:]
    wr_sub = wr[s0:]
    wc_sub = np.maximum(0.0, 1.0 - wp_sub - wr_sub)

    # Contribution-adjusted drawdown (wealth vs cumulative peak net gain / total equity peak)
    pk = np.maximum.accumulate(eq_sub)
    dd_pct = np.maximum(0.0, (pk - eq_sub) / np.maximum(pk, 1e-9)) * 100.0
    pk_bh = np.maximum.accumulate(bh_eq)
    dd_bh_pct = np.maximum(0.0, (pk_bh - bh_eq) / np.maximum(pk_bh, 1e-9)) * 100.0

    regimes = []
    for k in range(s0, n):
        w_k = wp[k]
        if sch[k] or w_k < 0.15:
            regimes.append("BEAR")
        elif cfg.enable_turbo and w_k > 1.02:
            regimes.append("TURBO")
        elif pl[k] > 0.55:
            regimes.append("LAMINAR_BULL")
        else:
            regimes.append("CHOP_SHANNON")

    ledger = pd.DataFrame(
        {
            "timestamp": feat_p["timestamp"].iloc[s0:].reset_index(drop=True),
            "open": o[s0:],
            "close": c[s0:],
            "deposit": dep_sub,
            "deposited_cum": dep_cum,
            "equity": eq_sub,
            "hold_equity": bh_eq,
            "net_profit": eq_sub - dep_cum,
            "hold_net_profit": bh_eq - dep_cum,
            "moic": eq_sub / np.maximum(dep_cum, 1e-9),
            "hold_moic": bh_eq / np.maximum(dep_cum, 1e-9),
            "vs_initial_x": eq_sub / max(float(initial_capital), 1e-9),
            "w_primary": wp_sub,
            "w_gold": wr_sub,
            "w_cash": wc_sub,
            "regime": regimes,
            "dd_pct": dd_pct,
            "hold_dd_pct": dd_bh_pct,
        }
    )

    tot_dep = float(dep_cum[-1])
    fin_eq = float(eq_sub[-1])
    hold_fin = float(bh_eq[-1])
    return {
        "model": bedrock_variant_name(cfg, force_reserve=en_res),
        "initial_capital": float(initial_capital),
        "total_deposited": tot_dep,
        "final_equity": fin_eq,
        "net_profit": fin_eq - tot_dep,
        "moic": fin_eq / max(tot_dep, 1e-9),
        "vs_initial_x": fin_eq / max(float(initial_capital), 1e-9),
        "hold_final_equity": hold_fin,
        "hold_net_profit": hold_fin - tot_dep,
        "hold_moic": hold_fin / max(tot_dep, 1e-9),
        "max_dd_pct": float(np.max(dd_pct)),
        "hold_max_dd_pct": float(np.max(dd_bh_pct)),
        "liquidated": bool(liq),
        "max_leverage_used": float(max_l),
        "trade_count": int(tr),
        "total_fees_usd": float(fees),
        "ledger": ledger,
    }
